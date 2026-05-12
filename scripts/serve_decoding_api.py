from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from decoding_runtime import ROOT, Stage10aDecoderRuntime, Stage10bDecoderRuntime, create_default_decoder_runtime
    from encoding_runtime import Stage09EncodingRuntime, create_default_encoding_runtime
except ModuleNotFoundError:
    from .decoding_runtime import ROOT, Stage10aDecoderRuntime, Stage10bDecoderRuntime, create_default_decoder_runtime
    from .encoding_runtime import Stage09EncodingRuntime, create_default_encoding_runtime


class DecodingRequest(BaseModel):
    coordinates: dict[str, float] = Field(default_factory=dict)
    samplePrior: bool = False
    seed: Optional[int] = None


class EncodingRequest(BaseModel):
    imageDataUrl: str = Field(min_length=1)
    imageName: str = "uploaded-image"
    regions: Optional[list[str]] = None
    includeLowConfidence: bool = False


def create_app(
    runtime: Stage10aDecoderRuntime | Stage10bDecoderRuntime,
    encoding_runtime: Stage09EncodingRuntime | None = None,
) -> FastAPI:
    app = FastAPI(title="Visual TDA Inference API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost):\d+$",
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict:
        metadata = runtime.metadata()
        return {
            "loaded": True,
            "backend": metadata["backend"],
            "checkpointPath": metadata["checkpointPath"],
            "experimentName": metadata["experimentName"],
            "stage": metadata["stage"],
            "encodingLoaded": encoding_runtime is not None,
        }

    @app.get("/api/decoding/model")
    def decoding_model() -> dict:
        return runtime.metadata()

    @app.post("/api/decoding")
    def decode(request: DecodingRequest) -> dict:
        try:
            image_data_url = runtime.generate_data_url(
                request.coordinates,
                sample_prior=request.samplePrior,
                seed=request.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Decoding inference failed: {exc}") from exc
        metadata = runtime.metadata()
        image_size = metadata["imageSize"]
        return {
            "imageDataUrl": image_data_url,
            "width": image_size["width"],
            "height": image_size["height"],
            "backend": metadata["backend"],
            "experimentName": metadata["experimentName"],
        }

    @app.get("/api/encoding/model")
    def encoding_model() -> dict:
        if encoding_runtime is None:
            raise HTTPException(status_code=503, detail="Encoding runtime is not loaded.")
        return encoding_runtime.metadata()

    @app.post("/api/encoding")
    def encode(request: EncodingRequest) -> dict:
        if encoding_runtime is None:
            raise HTTPException(status_code=503, detail="Encoding runtime is not loaded.")
        try:
            return encoding_runtime.predict_data_url(
                request.imageDataUrl,
                image_name=request.imageName,
                regions=request.regions,
                include_low_confidence=request.includeLowConfidence,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Encoding inference failed: {exc}") from exc

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve Stage 10a Visual TDA decoding inference API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--root", type=Path, default=ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = create_default_decoder_runtime(root=args.root)
    encoding_runtime = create_default_encoding_runtime(root=args.root)
    app = create_app(runtime, encoding_runtime=encoding_runtime)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()