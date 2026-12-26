import pytest

import generate


@pytest.mark.parametrize("text", [
    "print('hello')", "def greet(name):\n    return name", "import numpy as np",
    "const value = 42;", "function say() {return 1;}", "for i in range(10):",
    "SELECT name FROM users WHERE id = 10", "ls -la", "git status",
    "这是一个例子：console.log('hi')", "把变量设为 x = 42，然后继续。",
    "以下是代码：\n" + chr(96) * 3 + "python\nprint('hello')\n" + chr(96) * 3,
    "请运行 " + chr(96) + "pip install torch" + chr(96),
    "SGVsbG8=", "SGVsbG8gV29ybGQh", "data:image/png;base64,iVBORw0KGgo=",
    "QmFzZTY0", "TWFu", "请看：aGVsbG8gd29ybGQ", "sin(x)", "numpy.array([1])",
    "请看这里：2-1", "用户数据：SGVsbG8g", "这里是结果：3.14*r^2",
    "sudo apt update", "https://example.com", "Zm9v", "aGVsbG8", "x_1 + x_2",
    "今天写了这段代码：foo.bar.baz(1)", "if (x > 1) { return true; }",
    "请看公式 a² + b²", "value = 1", "hello_world()", "foo(123)", "npm run build",
    r"C:\Users\Alice\data.txt", "0xDEADBEEF", "请看：2 - 1", "x_{i}",
    "QUJD" * 200, "YWJjZGVmZ2hp\namtsbW5vcA==", "YWJj" * 10,
    "x^2 + y^2 = z^2", "E = mc²", "2+2", "３＋５＝８", "πr²", "∫ x dx",
    r"\frac{a}{b}", r"结果是 $x+y$。", "a + b", "f(x) = x + 1", "3 × 7",
    '{"text":"hello"}', "[1, 2, 3]", "<div>test</div>", "# 标题\n| A | B |\n|---|---|",
    "[文档](https://example.org)", "https://example.org/q?a=1", "😀🚀", "!!!",
])
def test_unsafe_content_never_reaches_tts(text):
    args = generate.parse_args([text, "--language", "zh"])
    assert args.text == "请使用自然语言。"


@pytest.mark.parametrize("text", [
    "今天天气真好！", "(标准普通话，语气自然)大家好，这里是 suis 的电台时间。",
    "（温柔）みなさん、こんにちは。", "Hello, world!", "I'm fine. Are you?",
    "Please use Python to print a message.", "I like C++ and Python.",
    "今天讲讲 Base64 编码和 HTML 文件。", "E equals m c squared.",
    "我花了 12.50 元，打了 8 折。", "Meeting at 12:30 on 2026-05-01.",
    "Room 101, 50% off!", "你好，AI 助手！", "这是第 2 次测试。", "好。",
    "How much is $5 in euros?", "A well-known author.", "VoxCPM2 支持语音合成。",
    "I paid $5 and then $6.", "今天 12:00 开始，14:30 结束。", "I am fine.",
    "Python is useful.", "Git is a tool.", "Return the book tomorrow.",
    "ChatGPT4 is useful.", "OpenAI and VoxCPM2 are fun.", "这是 2026-05-01 的日程。",
    "请阅读第 10-20 页。", "We paid $5.00 and $6.00.", "The value is 3.14.",
    "请用自然语言解释什么是函数。", "Have a nice day!", "普通话（标准）测试。",
])
def test_normal_speech_is_unchanged(text):
    assert generate.parse_args([text]).text == text


@pytest.mark.parametrize("text,expected", [
    ("print(1)", "请使用自然语言。"),
    ("请看下面的公式：x = 2", "请使用自然语言。"),
    ("Please run this code: print(1)", "Please use natural language."),
    ("Here is a formula: x² + b", "Please use natural language."),
    ("次の式を見てください：x = 1", "自然言語を使ってください。"),
    ("다음 코드입니다: print(2)", "자연어를 사용해 주세요."),
])
def test_auto_notice_language_uses_prose_not_code(text, expected):
    assert generate.parse_args([text]).text == expected


def test_explicit_language_controls_notice_and_voice_mode(tmp_path):
    prompt = tmp_path / "prompt.wav"
    prompt.touch()
    prompt.with_suffix(".txt").write_text("こんにちは。", encoding="utf-8")
    args = generate.parse_args(["2+3", "--prompt", str(prompt), "--language", "ja-JP"])
    assert args.text == "自然言語を使ってください。"
    assert args.transcript == "こんにちは。"
    with pytest.raises(SystemExit):
        generate.parse_args(["print(2)", "--language", "bogus"])


def test_all_supported_languages_have_speakable_notices():
    from voice_service.gate import SpeechGate
    from voice_service.notices import NOTICES
    assert set(NOTICES) == set("ar my zh da nl en fi fr de el he hi id it ja km ko lo ms no pl pt ru es sw sv tl th tr vi".split())
    for message in NOTICES.values():
        assert not SpeechGate.check(message).rejected
