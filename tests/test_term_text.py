"""Chinese term readings are applied to speech only and never split mid-reading."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tts_pipeline.term_text import TermReadings, split_term_text


READINGS = {"1+8+N": "一加八加 N", "PC": "P C", "PPT": "P P T"}


def test_long_mixed_paragraph_keeps_its_readings_and_sentence_order():
    text = ("周日上午的展览以1+8+N为主题，入口处摆着互动模型，孩子们排队体验。"
            "小组先在PC上打开画图软件，然后把几张插画放进活动介绍。"
            "下午用PPT回顾体验时，大家又举了三个1+8+N的例子。")
    chunks = split_term_text(text, 24, READINGS)
    assert "".join(chunks) == text.replace("1+8+N", "一加八加 N").replace("PC", "P C").replace("PPT", "P P T")
    assert len(chunks) > 2
    assert all(part.strip() and len(part) <= 24 for part in chunks)
    assert sum(part.count("一加八加 N") for part in chunks) == 2
    assert any("P P T" in part for part in chunks)


def test_matches_longest_literal_once_at_han_but_not_inside_identifiers():
    rules = {"PC": "P C", "PC+": "增强电脑", "电脑": "PC", "1+8+N": "组合", "3": "三"}
    text = "电脑和PC、PC+，IPC、PCs、PowerPC、PC2，1+8+N与11+8+N、13和3.8及8.3。"
    result = "".join(split_term_text(text, 100, rules))
    assert result == "PC和P C、增强电脑，IPC、PCs、PowerPC、PC2，组合与11+8+N、13和3.8及8.3。"


def test_prefers_sentence_with_closing_quote_then_clause_and_keeps_spaces():
    text = "有人问：“好了吗？”可以继续，马上出发，我们明天再检查。"
    chunks = split_term_text(text, 13)
    assert chunks == ["有人问：“好了吗？”", "可以继续，马上出发，", "我们明天再检查。"]
    assert split_term_text("今天开会。 Next week 回来。", 12)[0] == "今天开会。 "


@pytest.mark.parametrize("token", ["Transformer", "7,382.9%", "A800", "Qwen3-TTS", "1+8+N"])
def test_protects_words_and_numbers_that_fit(token):
    text = "开场白是" + token + "这里介绍一下。"
    chunks = split_term_text(text, len(token) + 1)
    assert "".join(chunks) == text
    assert any(token in part for part in chunks)
    assert all(0 < len(part) <= len(token) + 1 for part in chunks)


def test_long_identifier_fallback_and_atomic_spaced_reading():
    text = "前边是PPT才开始" + "Z" * 29
    chunks = split_term_text(text, 6, READINGS)
    assert "".join(chunks) == text.replace("PPT", "P P T")
    assert any("P P T" in part for part in chunks)
    assert all(part.strip() and len(part) <= 6 for part in chunks)
    with pytest.raises(ValueError, match="max_chars_zh"):
        split_term_text(text, 4, READINGS)


@pytest.mark.parametrize("rules", [[], {"": "无"}, {"PC": " "}, {"PC": 3}, {8: "八"},
                                   {"A": []}, {"A": ["a", " "]}, {"A": ["a", None]}])
def test_rejects_malformed_rules(rules):
    with pytest.raises(ValueError, match="pronunciations"):
        split_term_text("有效文本", 80, rules)


def test_shipped_readings_match_whole_terms_and_preserve_product_names():
    path = Path(__file__).resolve().parents[1] / "configs/terms.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))["text"]
    rules = config["pronunciations"]
    context = config["pronunciation_context"]
    assert context.keys() <= rules.keys()
    prepared = TermReadings(rules, context=context, choice="first")
    limit = config["max_chars_zh"]
    for key, values in prepared.options.items():
        assert all(0 < len(value) <= limit for value in values)
        assert split_term_text("有" + key + "。", limit, prepared) == ["有" + values[0] + "。"]
    text = "测试CANN版本、ADS 5.0、NAT网关、华为路由 AX3 Pro、Massive MIMO和Flexus云服务器X实例。"
    assert split_term_text(text, limit, prepared) == [
        "测试看N版本、A D S 五点零、Nat网关、华为路由 A 叉 三 Pro、Massive Mimo和Flexus云服务器叉实例。"]
    model = "AirEngine 6760-X1 & 6760-X1E三频Wi-Fi 6 AP"
    assert prepared.options[model] == [
        "Air Engine 六七六零 叉 一、六七六零 叉 一 E三频WiFi 六 A P",
        "Air Engine 六七六零 X 一、六七六零 X 一 E三频WiFi 六 A P"]
    assert split_term_text("CANN版本", limit, rules) == ["看N"]


def test_invalid_choice_or_context():
    with pytest.raises(ValueError, match="pronunciation_choice"):
        TermReadings({"A": "a"}, choice="unknown")
    for template in ("lost", "{}{}", 123):
        with pytest.raises(ValueError, match="pronunciation_context"):
            TermReadings({"A": "a"}, context={"A": template})
