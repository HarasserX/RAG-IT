
from src.ingestion.cleaner import clean_text


def test_preserve_linux_commands():
    text = "df     -h\nchmod     755 /var/www/html"

    result = clean_text(text)

    assert "df -h" in result
    assert "chmod 755 /var/www/html" in result


def test_preserve_ip_address():
    text = "IP: 192.168.1.1"

    result = clean_text(text)

    assert "192.168.1.1" in result


def test_preserve_windows_path():
    text = r"Path: C:\Windows\System32"

    result = clean_text(text)

    assert r"C:\Windows\System32" in result


def test_normalize_whitespace():
    text = "Hello     World"

    result = clean_text(text)

    assert result == "Hello World"
