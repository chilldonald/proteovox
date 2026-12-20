from pydantic import BaseModel, Field, ConfigDict


class GenerationConfig(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, ge=0, le=1)
    max_output_tokens: int = Field(default=1024, gt=0)
    stream: bool = True