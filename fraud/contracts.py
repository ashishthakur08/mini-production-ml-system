"""Validation shared by the API and CSV scorer."""

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from .model import PCA


MAX_BATCH = 1000


class TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_pca_coverage(self):
        if sum(getattr(self, name) is None for name in PCA) > 5:
            raise ValueError("At most five PCA fields may be missing.")
        return self


Transaction = create_model(
    "Transaction",
    __base__=TransactionBase,
    transaction_id=(str, Field(min_length=1, max_length=128)),
    Time=(float, Field(ge=0)),
    Amount=(float, Field(ge=0)),
    **{name: (float | None, None) for name in PCA},
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH)
