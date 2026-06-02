from pathlib import Path
p = Path(r"D:\Personal\Programas\character-chat-suite\tests\test_chat_burst_validation.py")
b = p.read_bytes()
if b"\x00" in b:
    p.write_text(b.decode("utf-16-le"), encoding="utf-8", newline="\n")
    print("fixed test")
else:
    print("test ok")
