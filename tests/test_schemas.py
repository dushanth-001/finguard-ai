import pytest
from pydantic import ValidationError
from src.api.schemas import Customer, UserCreate


def test_valid_customer(risky):
    Customer(**risky)


@pytest.mark.parametrize("field,value", [
    ("age", 5), ("age", 150), ("monthly_income", -100),
    ("revolving_utilization", 3), ("past_due_90", -1),
])
def test_invalid_customer(risky, field, value):
    risky[field] = value
    with pytest.raises(ValidationError):
        Customer(**risky)


def test_short_password_rejected():
    with pytest.raises(ValidationError):
        UserCreate(username="abc", password="123")