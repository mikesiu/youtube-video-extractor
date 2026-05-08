import logging
import re
import sys


class RedactSecretsFilter(logging.Filter):
    """Redact API key patterns and explicit openai_api_key mentions from log records."""

    _sk = re.compile(r"sk-[A-Za-z0-9_-]{8,}")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if "openai_api_key" in msg.lower():
            record.msg = "[REDACTED: request field]"
            record.args = ()
            return True
        if "sk-" in msg:
            record.msg = self._sk.sub("sk-[REDACTED]", str(record.msg))
            if record.args:
                record.args = tuple(
                    self._sk.sub("sk-[REDACTED]", str(a)) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    root = logging.getLogger()
    if not any(type(f) is RedactSecretsFilter for f in root.filters):
        root.addFilter(RedactSecretsFilter())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
