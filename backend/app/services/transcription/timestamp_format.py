def format_display_timestamp(seconds: float) -> str:
    """Render seconds as mm:ss or hh:mm:ss for API `timestamp` field."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"
