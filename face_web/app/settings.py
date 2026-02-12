from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    db_path: str = Field('/data/faces.db', alias='DB_PATH')
    faiss_index_path: str = Field('/data/faiss.index', alias='FAISS_INDEX_PATH')
    media_root: str = Field('/media', alias='MEDIA_ROOT')
    models_dir: str = Field('/models', alias='MODELS_DIR')
    insightface_model: str = Field('buffalo_l', alias='INSIGHTFACE_MODEL')

    top_k: int = Field(5, alias='TOP_K')
    min_score: float = Field(0.45, alias='MIN_SCORE')

    video_stride: int = Field(10, alias='VIDEO_STRIDE')

    camera_enable: int = Field(0, alias='CAMERA_ENABLE')
    camera_source: str = Field('0', alias='CAMERA_SOURCE')
    camera_fps: int = Field(10, alias='CAMERA_FPS')


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
