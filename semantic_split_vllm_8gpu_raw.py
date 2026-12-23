#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3.8-27B 术语原文语义切分。默认 8 卡，4 个独立 vLLM 实例，每个 TP=2。
输入 JSONL 支持 {"term":"...", "id":1, "text":"...", "audio":"/path.wav"} 和旧版术语、句子。
只将原始术语和正文送入模型。保留所有原字段，另写 split_text，换行表示短语边界。
无需读取音频或 Excel。使用输入行号定位记录，允许不同术语的 id 相同。
主进程动态分配批次，子进程只加载各自的 GPU。每批持久化，最终按原始顺序合并。
直接运行使用下方默认路径。加 --dry-run 可只检查输入，无需 GPU 或模型。
"""

import argparse
import os
import sys
import re
import json
import time
import hashlib
import shutil
import signal
import traceback
from collections import Counter
import multiprocessing as mp
from pathlib import Path
from dataclasses import dataclass
from queue import Empty

# ======================= 路径（请改成真实路径） =====================
MODEL_PATH = "/data/yb/models/Qwen3.8-27B"
RESULT_DIR = Path("/data/data_process/yb/multilingual_asr/data/TTS-texts-20261223")
INPUT_JSONL = RESULT_DIR / "with_audio.jsonl"
OUTPUT_JSONL = RESULT_DIR / "tts_split.jsonl"

# ======================= 八卡 / 大 Batch =============================
GPU_GROUPS = ("0,1", "2,3", "4,5", "6,7")  # 实际可用 GPU ID，四组不能重复
TENSOR_PARALLEL_SIZE = 2
DTYPE = "bfloat16"
GPU_MEMORY_UTILIZATION = 0.90
BATCH_SIZE = 2048              # 每个 worker 每批提交 2048 个独立请求
MAX_NUM_SEQS = 512             # 每组实际并发调度序列数的上限
MAX_NUM_BATCHED_TOKENS = 32768
MAX_MODEL_LEN = 8192
MAX_NEW_TOKENS = 2048         # 首次推理的输出上限（另有按文本长度动态限制）
RETRY_MAX_NEW_TOKENS = 2048
TEMPERATURE = 0.0
RETRY_TEMPERATURE = 0.20
RETRY_ROUNDS = 1               # 只重推校验失败的行
SEED = 42
ENABLE_PREFIX_CACHING = True
ENABLE_CHUNKED_PREFILL = True
DISABLE_MULTIMODAL = True      # 只有文本，不需要图像/视频输入
MAX_CJK_CHARS = 15            # 拒绝明显过长切分；不计指定术语（不是1秒硬判定）
MAX_LATIN_WORDS = 10
MAX_ROWS = 0                  # 0=全部；可改 200/1000 做快速质量验证（使用不同输出路径）
USE_TQDM = False              # 四个进程的 tqdm 容易刷屏，默认打印逐批汇总
STATS_INTERVAL_SECONDS = 15

TEXT_FIELD = "text"
TERM_FIELD = "term"
OUTPUT_FIELD = "split_text"

# ======================= 精简中文术语 Prompt =========================
# 直接按原句切分。示例使用真实换行，与模型应返回的格式一致。
SYSTEM_PROMPT = """给中文技术口语分段。输入 JSON 中 term 是需要保护的术语，text 是待切分的原文。只输出 text 原文，每个自然短语一行。唯一允许的改动是插入换行。字词、重复、空格、大小写、数字和标点必须完整保留。不要输出标题、解释、编号或JSON。不要把缩写或型号改写成拼读形式。
每段通常5～10个汉字，语义需要时可到15字。优先保留完整的主谓、动宾、介宾和固定搭配。不要逐词切，不要单独留下“加、靠、把、是、了”。短小的完整句可独立成行，列举时可把相邻几项放在同一行。标点跟前文，句末换行。term 每次出现时都必须完整保留，长度不计入15字限制。英文单词、产品型号和数值单位内部不能断开。

示例原句
上周三下午在松山湖的跨部门拉通会上，我刚把1+8+N的进展投到屏幕上。
正确输出
上周三下午
在松山湖的
跨部门拉通会上，
我刚把1+8+N的进展
投到屏幕上。

示例原句
是整条手机产品线加账号体系，边界靠认证清单管，不是无限摊。
正确输出
是整条手机产品线
加账号体系，
边界靠认证清单管，
不是无限摊。

示例原句
我们在Mate 70 Pro上测试了ADS 5.0，效果不错。
正确输出
我们在Mate 70 Pro上
测试了ADS 5.0，
效果不错。

现在只输出待处理原句的分段正文。"""
RETRY_NOTE = "\n重新按原文切分，核对每个字符。保持术语完整，避免过碎或过长。"

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
TAG_RE = re.compile(r"<(?:spk\d+|[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{2,8})*)>")
# 保留英文单词、连续技术型号、数字/时间/小数等。
ATOMIC_RE = re.compile(r"[A-Za-z0-9]+(?:[._+:/#'’\-][A-Za-z0-9]+)*(?:[%％])?")
FENCE_RE = re.compile(r"^```(?:json|text)?\s*([\s\S]*?)\s*```$", re.I)


@dataclass
class Item:
    line: int
    offset: int
    row: object = None
    raw: str = ""
    sentence: str = ""
    terms: tuple = ()
    parts: object = None
    error: str = ""
    last_output: str = ""
    src_tokens: int = 0


def jd(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def log(message, worker=None):
    prefix = f"[实例{worker}]" if worker is not None else "[主进程]"
    print(f"{prefix} {message}", flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def input_identity(path):
    s = path.stat()
    return {"path": str(path), "size": s.st_size, "mtime_ns": s.st_mtime_ns}


def config_signature(model, inp, out):
    d = {
        "input": input_identity(inp),
        "output": str(out),
        "model": str(model),
        "model_config": sha((model / "config.json").read_bytes()),
        "prompt": sha((SYSTEM_PROMPT + RETRY_NOTE).encode()),
        "fields": [TEXT_FIELD, TERM_FIELD, OUTPUT_FIELD],
        "sampling": [DTYPE, TEMPERATURE, RETRY_TEMPERATURE, SEED, RETRY_ROUNDS,
                     MAX_MODEL_LEN, MAX_NEW_TOKENS, RETRY_MAX_NEW_TOKENS],
        "validation": [MAX_CJK_CHARS, MAX_LATIN_WORDS],
        "batch_size": BATCH_SIZE,
        "max_rows": MAX_ROWS,
        "algorithm": "term-text-split-v2",
    }
    return sha(jd(d).encode())


def make_manifest(inp, signature):
    """一次扫描建立固定批次的字节范围；无需复制输入或把全文载入内存。"""
    jobs = []
    count = 0
    start = 0
    first_line = 1
    with open(inp, "rb") as f:
        while not MAX_ROWS or count < MAX_ROWS:
            raw = f.readline()
            if not raw:
                break
            count += 1
            if count % BATCH_SIZE == 0:
                jobs.append({"id": len(jobs), "start": start, "end": f.tell(),
                             "first_line": first_line, "count": count-first_line+1})
                start = f.tell()
                first_line = count + 1
        if count >= first_line:
            jobs.append({"id": len(jobs), "start": start, "end": f.tell(),
                         "first_line": first_line, "count": count-first_line+1})
    # 小数据（例如几百条试跑）也尽可能使用全部可用 worker。
    # 2048 是批次上限，而不是强制的最低任务粒度。
    workers = min(len(GPU_GROUPS), count)
    if workers > 1 and len(jobs) <= workers:
        base, remainder = divmod(count, workers)
        if base + bool(remainder) <= BATCH_SIZE:
            jobs = []
            with open(inp, "rb") as f:
                first_line = 1
                for k in range(workers):
                    n = base + int(k < remainder)
                    start = f.tell()
                    for _ in range(n):
                        if not f.readline():
                            raise RuntimeError("重新分配批次时输入被截断")
                    jobs.append({"id":k, "start":start, "end":f.tell(),
                                 "first_line":first_line, "count":n})
                    first_line += n
    return {"signature": signature, "rows": count, "jobs": jobs,
            "input": input_identity(inp)}


def job_paths(work, job):
    stem = f"batch_{job['id']:08d}"
    return work / (stem+".jsonl"), work / (stem+".failed.jsonl"), work / (stem+".done.json")


def load_done(work, job):
    out, err, marker = job_paths(work, job)
    if not marker.is_file():
        return None
    d = json.loads(marker.read_text(encoding="utf-8"))
    if d.get("job") != job:
        raise RuntimeError(f"断点与当前批次不匹配: {marker}")
    if not out.is_file() or not err.is_file():
        raise RuntimeError(f"已提交批次缺失文件: {marker}")
    if out.stat().st_size != d["output_bytes"] or err.stat().st_size != d["error_bytes"]:
        raise RuntimeError(f"已提交批次文件大小异常: {marker}")
    if d["ok"] + d["failed"] + d["malformed"] != job["count"]:
        raise RuntimeError(f"已提交批次统计异常: {marker}")
    return d


def read_fields(row):
    """Never use a prior segmentation as the original sentence of a legacy row."""
    if TERM_FIELD in row:
        term_key, text_key = TERM_FIELD, TEXT_FIELD
    else:
        term_key, text_key = "术语", "句子"
    raw_terms = row.get(term_key)
    if isinstance(raw_terms, str):
        raw_terms = [raw_terms]
    if (not isinstance(raw_terms, list) or not raw_terms
            or any(not isinstance(t, str) or not t.strip() for t in raw_terms)):
        raise ValueError(f"需要非空术语字段 {TERM_FIELD} 或旧版术语")
    terms = tuple(dict.fromkeys(t.strip() for t in raw_terms))
    sentence = row.get(text_key)
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError(f"缺少非空字符串字段 {text_key}")
    if "\n" in sentence or "\r" in sentence:
        raise ValueError(f"{text_key} 已含换行，请使用未切分的原文")
    if row.get(OUTPUT_FIELD) not in (None, ""):
        raise ValueError(f"已有 {OUTPUT_FIELD}，请使用未切分的输入")
    if row.get("timestamps") or row.get("alignment_texts"):
        raise ValueError("请使用原始数据，不能将已有逐段时间戳或读法挂到新边界")
    return sentence, terms


def read_job(inp, job):
    items = []
    with open(inp, "rb") as f:
        f.seek(job["start"])
        while f.tell() < job["end"]:
            offset = f.tell()
            raw = f.readline()
            if not raw:
                raise RuntimeError("输入文件在运行期间发生截断")
            item = Item(line=job["first_line"] + len(items), offset=offset)
            item.raw = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            try:
                item.row = json.loads(raw.decode("utf-8-sig"))
                if not isinstance(item.row, dict):
                    raise ValueError("JSONL 行不是对象")
                item.sentence, item.terms = read_fields(item.row)
            except (ValueError, TypeError, UnicodeError) as exc:
                item.error = f"输入错误: {exc}"
            items.append(item)
        if f.tell() != job["end"] or len(items) != job["count"]:
            raise RuntimeError(f"输入文件与批次边界不一致: batch={job['id']}")
    return items


def original_ranges(source, terms):
    """标记不能从内部切开的原文范围。"""
    ranges = []
    for term in terms:
        pos = 0
        while True:
            a = source.find(term, pos)
            if a < 0:
                break
            ranges.append((a, a+len(term), term))
            pos = a + len(term)
    for m in ATOMIC_RE.finditer(source):
        ranges.append((m.start(), m.end(), m.group()))
    tags = list(TAG_RE.finditer(source))
    for i, m in enumerate(tags):
        ranges.append((m.start(), m.end(), m.group()))
        if i and tags[i-1].end() == m.start():
            ranges.append((tags[i-1].start(), m.end(), "连续标签"))
    return ranges


def align_whitespace(source, segments):
    """分段边界的空白从原文恢复，非空白字符必须逐个一致。"""
    if not isinstance(segments, list) or not segments:
        raise ValueError("没有返回分段")
    if any(not isinstance(s, str) or not s.strip() for s in segments):
        raise ValueError("出现空段")
    if "".join(segments) == source:
        return segments
    fixed = []
    pos = 0
    for seg in segments:
        core = seg.strip()
        begin = pos
        while pos < len(source) and source[pos].isspace():
            pos += 1
        if not source.startswith(core, pos):
            raise ValueError(f"模型改写或遗漏了原文，位置约 {pos}")
        pos += len(core)
        fixed.append(source[begin:pos])
    if source[pos:].strip():
        raise ValueError("原文尾部遗漏")
    fixed[-1] += source[pos:]
    if "".join(fixed) != source:
        raise ValueError("无法逐字符重建原文")
    return fixed


def validate_parts(source, segments, terms):
    parts = align_whitespace(source, segments)
    forbidden = original_ranges(source, terms)
    offset = 0
    phrase_sizes = []
    sorted_terms = sorted(terms, key=len, reverse=True)
    for part in parts:
        end = offset + len(part)
        for a, b, phrase in forbidden:
            if a < end < b:
                raise ValueError(f"切断术语/单词/型号/标签: {phrase!r}")
        body = part.strip()
        if not any(ch.isalnum() for ch in body):
            raise ValueError("存在孤立标点或不可发声片段")
        if len(parts)>1 and body in ("把","靠","加","是","在","将","和","了","的","着","被","从","到","给","与"):
            raise ValueError(f"存在孤立单字 {body!r}")
        if not body.endswith(("。","！","？","!","?","；",";")):
            phrase_sizes.append(sum(c.isalnum() for c in body))
        check = TAG_RE.sub("", part)
        for term in sorted_terms:
            check = check.replace(term, "")
        n_cjk = len(CJK_RE.findall(check))
        if MAX_CJK_CHARS and n_cjk > MAX_CJK_CHARS:
            raise ValueError(f"中文片段明显过长: {part[:80]!r}")
        if MAX_LATIN_WORDS and len(LATIN_WORD_RE.findall(check)) > MAX_LATIN_WORDS:
            raise ValueError(f"英文片段明显过长: {part[:80]!r}")
        offset = end
    if (len(phrase_sizes)>=8 and sum(phrase_sizes)<4.2*len(phrase_sizes)
            and sum(v<=3 for v in phrase_sizes)>0.45*len(phrase_sizes)):
        raise ValueError("短片段过多，请按完整语义划分")
    if "".join(parts)!=source or any("\n" in p or "\r" in p for p in parts):
        raise ValueError("按行拼回后与原文不同")
    return parts


def parse_model_output(raw, item):
    text = raw.strip()
    if text.startswith("<think>") and "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    m = FENCE_RE.fullmatch(text)
    if m:
        text = m.group(1).strip()
    # 只接受正文；如果原句本身没有该符号，可兼容模型输出的分隔符。
    for sep in ("｜","|",r"\n"):
        if sep in text and sep not in item.sentence:
            text=text.replace(sep,"\n")
    pieces=[x for x in text.replace("\r\n","\n").replace("\r","\n").split("\n") if x.strip()]
    return validate_parts(item.sentence,pieces,item.terms)


def make_text(parts):
    return "\n".join(parts)


def render_prompt(tokenizer, item, retry):
    values = {
        TERM_FIELD: list(item.terms) if len(item.terms)>1 else item.terms[0],
        TEXT_FIELD: item.sentence,
    }
    messages = [
        {"role":"system","content":SYSTEM_PROMPT + (RETRY_NOTE if retry else "")},
        {"role":"user","content":jd(values)},
    ]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("非预期的 chat template 返回")
        ids = ids[0]
    return ids


def run_batch(llm, tokenizer, sampling_cls, items, worker):
    pending = [it for it in items if not it.error and it.parts is None]
    generated = 0
    retried = 0
    for rnd in range(RETRY_ROUNDS+1):
        if not pending:
            break
        prompts, params, submitted = [], [], []
        begin=time.monotonic()
        reasons=Counter()
        for item in pending:
            try:
                ids = render_prompt(tokenizer, item, rnd > 0)
                left = MAX_MODEL_LEN-len(ids)
                if left < 32:
                    item.error = f"输入超出上下文: prompt={len(ids)}"
                    continue
                # 按原文长度限制输出。重推只处理上轮失败的记录，避免短句占满上下文。
                if not item.src_tokens:
                    item.src_tokens=len(tokenizer.encode(item.sentence,add_special_tokens=False))
                natural_budget=max(128, int(item.src_tokens*(1.85 if not rnd else 2.1)) + (96 if not rnd else 144))
                cap=min(natural_budget, RETRY_MAX_NEW_TOKENS if rnd else MAX_NEW_TOKENS)
                sampling = sampling_cls(
                    temperature=TEMPERATURE if rnd==0 else RETRY_TEMPERATURE,
                    top_p=1.0 if rnd==0 else 0.95,
                    max_tokens=min(left, cap),
                    repetition_penalty=1.0,
                    seed=SEED+rnd,
                    skip_special_tokens=True,
                )
                prompts.append({"prompt_token_ids": ids})
                params.append(sampling)
                submitted.append(item)
            except (TypeError, ValueError, KeyError) as exc:
                item.error = f"构造 prompt 失败: {exc}"
        if not submitted:
            break
        if rnd:
            retried += len(submitted)
            log(f"第{rnd}轮重推 {len(submitted):,} 条", worker)
        started=time.monotonic()
        prompt_count=sum(len(p["prompt_token_ids"]) for p in prompts)
        before=generated
        log(f"第 {rnd+1} 轮，提交 {len(submitted):,} 条，平均输入 {prompt_count/len(prompts):.0f} tokens，构造耗时 {started-begin:.1f}s",worker)
        results = llm.generate(prompts, sampling_params=params, use_tqdm=USE_TQDM)
        returned=time.monotonic()
        if len(results) != len(submitted):
            raise RuntimeError("vLLM 返回的请求数量不一致")
        pending = []
        for item, result in zip(submitted, results):
            try:
                if not result.outputs:
                    raise ValueError("空模型输出")
                completion = result.outputs[0]
                generated += len(completion.token_ids)
                item.last_output = completion.text[:4096]
                if completion.finish_reason=="length":
                    raise ValueError("生成达到 token 上限")
                item.parts = parse_model_output(completion.text, item)
                item.error = ""
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                item.error = str(exc)
                reasons[re.split(r"[:：， ]",item.error)[0]]+=1
                if rnd < RETRY_ROUNDS:
                    pending.append(item)
        seconds=max(returned-started,0.001)
        log(f"第 {rnd+1} 轮推理 {seconds:.1f}s，校验 {time.monotonic()-returned:.1f}s，"
            f"平均输出 {(generated-before)/len(submitted):.1f} tokens，"
            f"推理 {len(submitted)/seconds:.2f} 条/s，校验失败 {sum(reasons.values())}，"
            f"主要原因 {dict(reasons.most_common(3))}",worker)
        del results
    return generated, retried


def write_row(f, obj):
    f.write(jd(obj).encode("utf-8") + b"\n")


def commit_job(work, job, items, generated, retried, elapsed, worker):
    out, err, marker = job_paths(work, job)
    out_tmp = out.with_name(out.name+".tmp")
    err_tmp = err.with_name(err.name+".tmp")
    ok=failed=malformed=0
    with open(out_tmp, "wb") as fo, open(err_tmp, "wb") as fe:
        for item in items:
            if not isinstance(item.row, dict):
                malformed += 1
                write_row(fe, {"_line":item.line,"_error":item.error,"_raw":item.raw})
                continue
            row = item.row.copy()
            if item.error or item.parts is None:
                failed += 1
                write_row(fe, {"_line":item.line,"_error":item.error or "未生成",
                               "_model_output":item.last_output,"record":row})
                continue
            row[OUTPUT_FIELD] = make_text(item.parts)
            if row[OUTPUT_FIELD].replace("\n","")!=item.sentence:
                raise RuntimeError(f"第 {item.line} 行写出前原文检查失败")
            ok += 1
            write_row(fo, row)
        for stream in (fo, fe):
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(out_tmp, out)
    os.replace(err_tmp, err)
    # marker 最后提交，确保它存在时两份结果文件已经持久化。
    d = {"job":job,"ok":ok,"failed":failed,"malformed":malformed,
         "output_bytes":out.stat().st_size,"error_bytes":err.stat().st_size,
         "generated_tokens":generated,"retried":retried,"elapsed":elapsed,"worker":worker}
    atomic_json(marker,d)
    return d


def create_engine(model, group):
    # 仅在具体 worker 进程导入 vLLM（父进程绝不初始化 CUDA）。
    os.environ["CUDA_VISIBLE_DEVICES"] = group
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import vllm
    from vllm import LLM, SamplingParams
    c = json.loads((model/"config.json").read_text(encoding="utf-8"))
    tc = c.get("text_config",c)
    heads = tc.get("num_attention_heads")
    kv = tc.get("num_key_value_heads")
    tp = TENSOR_PARALLEL_SIZE
    if isinstance(heads,int) and heads%tp:
        raise ValueError(f"attention heads={heads} 与 TP={tp} 不兼容")
    if isinstance(kv,int) and kv>0 and (
        (kv>=tp and kv%tp) or (kv<tp and tp%kv)
    ):
        raise ValueError(f"KV heads={kv} 与 TP={tp} 不兼容")
    kwargs = dict(
        model=str(model), tokenizer=str(model), trust_remote_code=False,
        dtype=DTYPE, tensor_parallel_size=tp, distributed_executor_backend="mp",
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        enable_prefix_caching=ENABLE_PREFIX_CACHING,
        enable_chunked_prefill=ENABLE_CHUNKED_PREFILL,
        enforce_eager=False, seed=SEED,
    )
    # 兼容之前已运行的 v0.16.0rc2：不要求新版本的 language_model_only 参数。
    if DISABLE_MULTIMODAL:
        kwargs["limit_mm_per_prompt"] = {"image":0,"video":0}
    print(f"[vLLM] {vllm.__version__}, GPU={group}, TP={tp}, "
          f"architecture={c.get('architectures')}", flush=True)
    llm = LLM(**kwargs)
    return llm,llm.get_tokenizer(),SamplingParams


def worker_loop(worker, group, model, inp, work, jobs, completions, factory):
    # 独立 session 便于 Ctrl+C 时只停止本脚本创建的 worker 及其 vLLM 子进程。
    if hasattr(os,"setsid"):
        try:
            os.setsid()
        except OSError:
            pass
    os.environ["CUDA_VISIBLE_DEVICES"] = group
    try:
        log(f"加载模型 GPU={group} TP={TENSOR_PARALLEL_SIZE}",worker)
        llm, tokenizer, sampling_cls = factory(model,group)
        log("模型加载完成",worker)
        while True:
            job = jobs.get()
            if job is None:
                break
            start = time.monotonic()
            items = read_job(inp,job)
            log(f"开始 Batch {job['id']}，原始行 {job['first_line']:,}～"
                f"{job['first_line']+job['count']-1:,}，{len(items):,} 条",worker)
            generated,retried = run_batch(llm,tokenizer,sampling_cls,items,worker)
            elapsed = max(time.monotonic()-start,0.001)
            d = commit_job(work,job,items,generated,retried,elapsed,worker)
            log(f"完成 Batch {job['id']}，成功 {d['ok']:,}，失败 {d['failed']:,}，"
                f"重推 {retried:,} 次，{len(items)/elapsed:.2f} 条/s，"
                f"{generated/elapsed:.1f} output tokens/s",worker)
            completions.put(d)
        log("退出",worker)
    except BaseException:
        traceback.print_exc()
        raise


def terminate_workers(processes):
    # 只清理本脚本内的进程组，不全局 kill Python 或 Docker。
    for p in processes:
        if not p.is_alive():
            continue
        try:
            if hasattr(os,"killpg") and os.getpgid(p.pid)==p.pid:
                os.killpg(p.pid,signal.SIGTERM)
            else:
                p.terminate()
        except ProcessLookupError:
            pass
    for p in processes:
        p.join(timeout=10)
        if p.is_alive():
            try:
                if hasattr(os,"killpg") and os.getpgid(p.pid)==p.pid:
                    os.killpg(p.pid,signal.SIGKILL)
                else:
                    p.kill()
            except ProcessLookupError:
                pass
            p.join(timeout=5)


def check_gpu_groups():
    flattened = []
    for group in GPU_GROUPS:
        ids = [s.strip() for s in group.split(",") if s.strip()]
        if len(ids)!=TENSOR_PARALLEL_SIZE:
            raise ValueError(f"GPU_GROUPS 中 {group} 的 GPU 数和 TP 不一致")
        flattened.extend(ids)
    if not flattened or len(flattened)!=len(set(flattened)):
        raise ValueError("GPU 分组为空或者存在重复 GPU")
    if BATCH_SIZE<=0 or MAX_NUM_SEQS<=0 or MAX_ROWS<0:
        raise ValueError("批次参数非法")


def merge_results(work, manifest, output, error, final_marker):
    fo_tmp = output.with_name(output.name+".merge.tmp")
    fe_tmp = error.with_name(error.name+".merge.tmp")
    counts = {"ok":0,"failed":0,"malformed":0}
    with open(fo_tmp,"wb") as fo, open(fe_tmp,"wb") as fe:
        for job in manifest["jobs"]:
            d = load_done(work,job)
            if d is None:
                raise RuntimeError(f"未完成 Batch {job['id']}，禁止合并")
            o,e,_ = job_paths(work,job)
            with open(o,"rb") as f:
                shutil.copyfileobj(f,fo,1024*1024)
            with open(e,"rb") as f:
                shutil.copyfileobj(f,fe,1024*1024)
            for key in counts:
                counts[key] += d[key]
        for f in (fo,fe):
            f.flush()
            os.fsync(f.fileno())
    if sum(counts.values())!=manifest["rows"]:
        raise RuntimeError("合并统计与输入行数不一致")
    os.replace(fo_tmp,output)
    os.replace(fe_tmp,error)
    atomic_json(final_marker,{"signature":manifest["signature"],**counts,
                             "output_bytes":output.stat().st_size,
                             "error_bytes":error.stat().st_size})
    return counts


def run(model_path, input_path, output_path, factory=create_engine):
    import fcntl
    check_gpu_groups()
    model=Path(model_path).expanduser().resolve()
    inp=Path(input_path).expanduser().resolve()
    out=Path(output_path).expanduser().resolve()
    err=out.with_name(out.name+".failed.jsonl")
    work=out.with_name(out.name+".work")
    if not inp.is_file():
        raise FileNotFoundError(f"输入不存在: {inp}")
    if not (model/"config.json").is_file():
        raise FileNotFoundError(f"模型目录缺少 config.json: {model}")
    if inp in (out,err) or out==err:
        raise ValueError("输入、输出和错误文件不能相同")
    out.parent.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    manifest_path=work/"manifest.json"
    final_marker=work/"finished.json"

    # 同一个输出目录只允许一个主进程，避免并发覆写。
    with open(work/"run.lock","a") as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"已有主进程正在使用 {work}") from None
        sig=config_signature(model,inp,out)
        if manifest_path.is_file():
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["signature"]!=sig:
                raise ValueError("输入/模型/Prompt/切分参数已经变化，请改 OUTPUT_JSONL；不能复用旧断点")
        else:
            if out.exists() or err.exists():
                raise FileExistsError("输出已存在但没有对应的八卡断点，请使用新的 OUTPUT_JSONL")
            log("扫描输入并建立动态批次索引...")
            manifest=make_manifest(inp,sig)
            if input_identity(inp)!=manifest["input"] or config_signature(model,inp,out)!=sig:
                raise RuntimeError("建立索引期间输入文件发生变化")
            if not manifest["rows"]:
                raise ValueError("输入 JSONL 没有记录")
            atomic_json(manifest_path,manifest)
        if final_marker.exists():
            final=json.loads(final_marker.read_text(encoding="utf-8"))
            if (final["signature"]!=sig or not out.is_file() or not err.is_file() or
                out.stat().st_size!=final["output_bytes"] or err.stat().st_size!=final["error_bytes"]):
                raise RuntimeError("最终输出与完成标记不匹配")
            log(f"此前已完成: 成功 {final['ok']:,}，失败 {final['failed']:,}，异常 {final['malformed']:,}")
            return 2 if final["failed"] or final["malformed"] else 0

        done={}
        pending=[]
        for job in manifest["jobs"]:
            d=load_done(work,job)
            if d:
                done[job["id"]]=d
            else:
                pending.append(job)
        resumed=sum(d["job"]["count"] for d in done.values())
        log(f"模型只接收 term 和 text，所有原字段保留，切分结果写入 {OUTPUT_FIELD}")
        log(f"模型: {model}\n输入: {inp}\n输出: {out}\n工作目录: {work}")
        log(f"GPU_GROUPS={GPU_GROUPS}, TP={TENSOR_PARALLEL_SIZE}, "
            f"每实例 Batch={BATCH_SIZE}, max_num_seqs={MAX_NUM_SEQS}, "
            f"max_num_batched_tokens={MAX_NUM_BATCHED_TOKENS}")
        log(f"总共 {manifest['rows']:,} 行 / {len(manifest['jobs']):,} 批，"
            f"断点复用 {resumed:,} 行，待运行 {len(pending):,} 批")
        if pending:
            # 各实例通过共享队列动态取下一个 batch。
            # 若某组先完成，它立即处理下一批，不等待其他组。
            ctx=mp.get_context("spawn")
            work_queue=ctx.Queue()
            completions=ctx.Queue()
            groups=GPU_GROUPS[:min(len(GPU_GROUPS),len(pending))]
            procs=[]
            try:
                for i,group in enumerate(groups,1):
                    p=ctx.Process(target=worker_loop,
                                  args=(i,group,model,inp,work,work_queue,completions,factory),
                                  name=f"semantic-split-tp2-{i}",daemon=False)
                    p.start()
                    procs.append(p)
                for job in pending:
                    work_queue.put(job)
                for _ in procs:
                    work_queue.put(None)
                start=time.monotonic()
                last_log=start
                processed_now=0
                while len(done)<len(manifest["jobs"]):
                    try:
                        d=completions.get(timeout=2)
                        job_id=d["job"]["id"]
                        if job_id not in done:
                            done[job_id]=d
                            processed_now+=d["job"]["count"]
                            elapsed=max(time.monotonic()-start,0.001)
                            log(f"总进度 {resumed+processed_now:,}/{manifest['rows']:,}，"
                                f"已提交 {len(done)}/{len(manifest['jobs'])} 批，"
                                f"当前轮次平均 {processed_now/elapsed:.2f} 条/s")
                    except Empty:
                        for p in procs:
                            if p.exitcode not in (None,0):
                                raise RuntimeError(f"{p.name} 异常退出，code={p.exitcode}")
                        if not any(p.is_alive() for p in procs):
                            # 队列结果丢失/延迟时以磁盘中原子提交的标记为准。
                            for job in pending:
                                d=load_done(work,job)
                                if d:
                                    done[job["id"]]=d
                            if len(done)<len(manifest["jobs"]):
                                raise RuntimeError("所有 worker 已结束，但仍有未完成批次")
                            break
                    now=time.monotonic()
                    if now-last_log>=STATS_INTERVAL_SECONDS:
                        log(f"运行中，已持久化 {sum(d['job']['count'] for d in done.values()):,}"
                            f"/{manifest['rows']:,} 行；活动 worker={sum(p.is_alive() for p in procs)}")
                        last_log=now
                for p in procs:
                    p.join()
                    if p.exitcode!=0:
                        raise RuntimeError(f"{p.name} 退出码 {p.exitcode}")
            except BaseException:
                log(f"中断/异常：已提交批次不会丢失。重新运行同一脚本继续处理，未提交批次会重跑。")
                terminate_workers(procs)
                raise
            finally:
                work_queue.cancel_join_thread()
                completions.cancel_join_thread()
                work_queue.close()
                completions.close()

        if input_identity(inp)!=manifest["input"]:
            raise RuntimeError("输入文件在推理期间被修改，禁止合并")
        log("所有批次完成，按输入顺序合并 JSONL...")
        c=merge_results(work,manifest,out,err,final_marker)
        log(f"完成: 成功 {c['ok']:,}，失败 {c['failed']:,}，格式异常 {c['malformed']:,}")
        log(f"输出文件: {out}\n错误文件: {err}")
        return 2 if c["failed"] or c["malformed"] else 0


def inspect_input(input_path):
    """Exercise the same batch reader as inference, without creating work files."""
    inp = Path(input_path).expanduser().resolve(strict=True)
    manifest = make_manifest(inp, "preview")
    if not manifest["rows"]:
        raise ValueError("输入 JSONL 没有记录")
    terms = set()
    counts = dict(valid=0, invalid=0, audio_paths=0, term_not_in_text=0)
    examples = []
    for job in manifest["jobs"]:
        for item in read_job(inp, job):
            if item.error:
                counts["invalid"] += 1
                if len(examples) < 5:
                    examples.append({"line": item.line, "error": item.error})
                continue
            counts["valid"] += 1
            terms.update(item.terms)
            audio = item.row.get("audio")
            counts["audio_paths"] += int(isinstance(audio, str) and bool(audio.strip()))
            if any(term not in item.sentence for term in item.terms):
                counts["term_not_in_text"] += 1
    report = {"input": str(inp), "rows": manifest["rows"], "terms": len(terms), **counts,
              "batches": len(manifest["jobs"]), "gpu_groups": list(GPU_GROUPS),
              "output_field": OUTPUT_FIELD, "input_errors": examples}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if counts["invalid"] else 0


def main(argv=None):
    global GPU_GROUPS, MAX_ROWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=INPUT_JSONL, help="原始 texts.jsonl 或合成后的 with_audio.jsonl")
    parser.add_argument("--output", help="默认在输入文件旁生成 tts_split.jsonl")
    parser.add_argument("--model", default=MODEL_PATH, help="本地语义切分语言模型目录")
    parser.add_argument("--gpus", help="按 TP=2 顺序分组，例如 0,1,2,3")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS, help="试跑前 N 行，默认 0 表示全部")
    parser.add_argument("--dry-run", action="store_true", help="仅检查数据，无需 GPU，不写文件")
    args = parser.parse_args(argv)
    if args.gpus is not None:
        ids = [v.strip() for v in args.gpus.split(",")]
        tp = TENSOR_PARALLEL_SIZE
        if not all(v.isdigit() for v in ids) or len(ids) % tp:
            parser.error(f"--gpus 需要按 {tp} 张一组给出数字编号")
        GPU_GROUPS = tuple(",".join(str(int(v)) for v in ids[i:i+tp]) for i in range(0, len(ids), tp))
    MAX_ROWS = args.max_rows
    check_gpu_groups()
    if args.dry_run:
        return inspect_input(args.input)
    out = args.output or (OUTPUT_JSONL if args.input == INPUT_JSONL else Path(args.input).with_name("tts_split.jsonl"))
    return run(args.model, args.input, out)


if __name__=="__main__":
    mp.freeze_support()
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        print(f"[错误] {e}",file=sys.stderr,flush=True)
        raise
