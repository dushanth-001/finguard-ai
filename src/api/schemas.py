from pydantic import BaseModel, Field


class UserCreate(BaseModel):
  username: str = Field(min_length=3, max_length=30)
  password: str = Field(min_length=6, max_length=64)


class Customer(BaseModel):
  revolving_utilization: float = Field(ge=0, le=1.5)
  age: int = Field(ge=18, le=100)
  past_due_30_59: int = Field(ge=0, le=20)
  debt_ratio: float = Field(ge=0, le=20)
  monthly_income: float = Field(gt=0, le=1_000_000)
  open_credit_lines: int = Field(ge=0, le=60)
  past_due_90: int = Field(ge=0, le=20)
  real_estate_loans: int = Field(ge=0, le=20)
  past_due_60_89: int = Field(ge=0, le=20)
  dependents: int = Field(ge=0, le=20)

  model_config = {
      "json_schema_extra": {
          "example": {
              "revolving_utilization": 0.95,
              "age": 28,
              "past_due_30_59": 3,
              "debt_ratio": 0.8,
              "monthly_income": 2500,
              "open_credit_lines": 4,
              "past_due_90": 2,
              "real_estate_loans": 0,
              "past_due_60_89": 1,
              "dependents": 3,
          }
      }
  }


class ChatRequest(BaseModel):
  question: str = Field(min_length=3, max_length=500)
  customer: Customer