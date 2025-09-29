import re
from datetime import datetime, timedelta
from typing import Optional, Tuple


def extract_dates_from_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract dates from natural language text"""
    # Simple date extraction patterns
    date_patterns = [
        r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
        r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
        r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
    ]

    dates = []
    for pattern in date_patterns:
        matches = re.findall(pattern, text)
        dates.extend(matches)

    # Return first two dates found
    departure = dates[0] if len(dates) > 0 else None
    return_date = dates[1] if len(dates) > 1 else None

    return departure, return_date


def extract_cities_from_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract origin and destination cities from text"""
    # Look for common patterns
    from_patterns = [
        r'from\s+([A-Za-z\s]+?)(?:\s+to|\s+→|\s+->)',
        r'leaving\s+([A-Za-z\s]+?)(?:\s+to|\s+for)',
    ]

    to_patterns = [
        r'to\s+([A-Za-z\s]+?)(?:\s|$|,|\.)',
        r'→\s*([A-Za-z\s]+?)(?:\s|$|,|\.)',
        r'->\s*([A-Za-z\s]+?)(?:\s|$|,|\.)',
    ]

    origin = None
    destination = None

    # Extract origin
    for pattern in from_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            origin = match.group(1).strip()
            break

    # Extract destination
    for pattern in to_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            destination = match.group(1).strip()
            break

    return origin, destination


def format_price(price: float) -> str:
    """Format price with currency symbol"""
    return f"${price:,.2f}"


def calculate_duration_days(checkin: str, checkout: str) -> int:
    """Calculate duration in days between check-in and check-out"""
    try:
        checkin_date = datetime.strptime(checkin, "%Y-%m-%d")
        checkout_date = datetime.strptime(checkout, "%Y-%m-%d")
        return (checkout_date - checkin_date).days
    except:
        return 0


def validate_date_format(date_str: str) -> bool:
    """Validate if date string is in correct format"""
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return True
    except:
        return False


def get_relative_date(days_ahead: int) -> str:
    """Get date string for X days from now"""
    target_date = datetime.now() + timedelta(days=days_ahead)
    return target_date.strftime("%Y-%m-%d")