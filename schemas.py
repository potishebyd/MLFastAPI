from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue


class ErrorResponse(BaseModel):
    code: str = Field(description="Машинный код ошибки")
    message: str = Field(description="Понятное описание ошибки")
    details: JsonValue = Field(default=None, description="Дополнительные сведения или null")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_available: bool
    dataset_loaded: bool
    dataset_row_count: int = Field(ge=0)


class FeatureVectorChurn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int


class DatasetRowChurn(FeatureVectorChurn):
    monthly_fee: float | None
    usage_hours: float | None
    support_requests: int | None
    account_age_months: int | None
    failed_payments: int | None
    region: str | None
    device_type: str | None
    payment_method: str | None
    autopay_enabled: int | None
    churn: int


class PredictionResponseChurn(BaseModel):
    churn: Literal[0, 1] = Field(description="0 — клиент останется, 1 — уйдёт")
    probabilities: dict[Literal["0", "1"], float] = Field(
        description='Вероятности классов: "0" — останется, "1" — уйдёт'
    )


class TrainingConfigChurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_type: Literal["logreg", "random_forest"] = Field(
        default="logreg", description="Тип классификатора"
    )
    hyperparameters: dict[str, JsonValue] = Field(
        default_factory=dict, description="Параметры конструктора выбранного классификатора"
    )


class TrainingMetricsChurn(BaseModel):
    accuracy: float = Field(ge=0, le=1, allow_inf_nan=False)
    f1: float = Field(ge=0, le=1, allow_inf_nan=False)
    roc_auc: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class TrainingRecordChurn(BaseModel):
    timestamp: AwareDatetime
    model_type: Literal["logreg", "random_forest"]
    hyperparameters: dict[str, JsonValue]
    metrics: TrainingMetricsChurn


class ModelMetricsResponseChurn(BaseModel):
    latest: TrainingRecordChurn | None
    history: list[TrainingRecordChurn]
    total: int = Field(ge=0, description="Число записей после фильтрации, до применения limit")
