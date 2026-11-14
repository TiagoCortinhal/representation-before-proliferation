# SPDX-License-Identifier: CC-BY-4.0
# Copyright (c) 2026 Tiago Cortinhal <tiagofilipe.fernandes@usc.es>,
#                     <tiago.cortinhal@icloud.com>

"""Extraction driver and counterpart verification gate for geometry controls."""

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np

from .control_geometry import (
    EXTRACTED_CONDITIONS,
    EXTRACTION_FILL_STRIDE,
)

if TYPE_CHECKING:
    from pathlib import Path


class ControlsExtractionMixin:
    """Extraction driver and untrained counterpart verification gate."""

    LEGACY_RANDOM = {
        "random_resnet50": "ResNet50",
        "random_vitb16": "Sup-ViT-B",
    }

    @staticmethod
    def counterpart_request(space: str):
        """(encoder, seed) if space names an untrained counterpart, else None."""
        if space.startswith("random_") and "_s" in space:
            stem, _, seed = space.rpartition("_s")
            if stem in ControlsExtractionMixin.LEGACY_RANDOM and seed.isdigit():
                return ControlsExtractionMixin.LEGACY_RANDOM[stem], int(seed)
        marker = "-random_s"
        if marker in space:
            base, _, seed = space.rpartition(marker)
            if base and seed.isdigit():
                return base, int(seed)
        return None

    def _encoder_spec(self, space: str, registry):
        """The encoder record for space, including untrained controls."""
        request = self.counterpart_request(space)
        if request is None:
            return registry.get(space)
        from ...encoders import EncoderZoo

        name, seed = request
        return EncoderZoo(self.config).random_spec(name, seed=seed)

    def extraction_fill(
        self,
        paths,
        store,
        index_of: dict,
        open_paths=None,
    ) -> float:
        """In-cone mean fill for flattening arms."""
        from ...inputs import FrameSource

        return FrameSource(self.config, condition="none").shared_fill(
            list(open_paths) if open_paths is not None else paths,
            store,
            index_of,
            every=EXTRACTION_FILL_STRIDE,
            keys=list(paths),
        )

    def prepared(
        self,
        position: int,
        path: str,
        condition: str,
        masked,
        fill: float,
        key: str | None = None,
        frames=None,
    ):
        """Prepare one frame under one of EXTRACTED_CONDITIONS."""
        from PIL import Image

        if condition not in EXTRACTED_CONDITIONS:
            raise KeyError(
                f"condition {condition!r} is not one of {list(EXTRACTED_CONDITIONS)}"
            )
        if frames is not None:
            # Use cached no-text frame directly
            frame_arr = frames.frame(key if key is not None else path)
            image = Image.fromarray(frame_arr.astype(np.uint8))
        else:
            raw_img = Image.open(path).convert("RGB")
            image = masked(raw_img, key if key is not None else path)

        if condition == "none":
            return image
        if condition in ("head_window", "outside_window"):
            return self.window_crop(position, condition, image)
        if condition == "b_reference":
            return self.b_reference(image)

        array = np.asarray(image, dtype=np.float32)
        if condition == "a_prime":
            array = self.a_prime_frame(array, position, fill)
        else:
            array = self.b_square_crop(array)
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

    def _verify_counterpart_gate(
        self,
        space: str,
        spec,
        device: str,
        zoo,
    ) -> tuple:
        """Check counterpart architecture against pretrained twin on CPU."""
        from ...encoders import loading

        name, seed = self.counterpart_request(space)
        if zoo.random_spec(name, seed=seed) != spec:
            raise SystemExit(
                f"{space}: spec gate check failed (specs differ). "
                "Refusing to extract."
            )

        gate_device = "cpu"
        pair = zoo.counterpart_pair(name, seed=seed, device=gate_device)
        fingerprint = pair["comparison"]

        if (
            fingerprint.get("comparable")
            and not fingerprint.get("same_architecture")
        ):
            raise SystemExit(
                f"{space}: untrained counterpart is NOT the same architecture "
                f"as {name}. parameters trained "
                f"{fingerprint['n_parameters']['trained']} vs random "
                f"{fingerprint['n_parameters']['random']}."
            )
        if not fingerprint.get("comparable"):
            print(
                f"WARNING {space} exposes no torch module; fingerprint skipped "
                f"({fingerprint.get('why')})",
                flush=True,
            )

        gate_print = zoo.fingerprint(pair["random"])
        del pair

        loaded = loading.load(spec, device)
        run_print = zoo.fingerprint(loaded)

        if gate_print.get("available") and run_print.get("available"):
            keys = (
                "n_parameters",
                "module_classes",
                "parameter_shapes",
                "buffer_shapes",
            )
            differing = [k for k in keys if gate_print.get(k) != run_print.get(k)]
            if differing:
                raise SystemExit(
                    f"{space}: counterpart on {device} != checked network on "
                    f"{gate_device}; {', '.join(differing)} differ."
                )

        fprint = dict(fingerprint)
        fprint["gate_device"] = gate_device
        fprint["run_device"] = device
        fprint["run_build_matches_gate_build"] = True
        return loaded, fprint

    def extract(
        self,
        space: str,
        condition: str,
        paths,
        store,
        index_of: dict,
        fill: float | None = None,
        device: str = "cuda",
        batch: int = 32,
        local_paths=None,
        frames=None,
        rows=None,
    ) -> tuple:
        """Re-embed cohort under one control, returning block and metadata."""
        from ...encoders import loading, registry, EncoderZoo
        from .detector_masks import masking_transform

        if condition not in EXTRACTED_CONDITIONS:
            raise KeyError(
                f"condition {condition!r} is not one of {list(EXTRACTED_CONDITIONS)}"
            )

        masked = masking_transform(store, index_of, "no-text")
        open_paths = list(local_paths) if local_paths is not None else list(paths)
        if len(open_paths) != len(paths):
            raise ValueError(
                f"local_paths has {len(open_paths)} entries for {len(paths)} frames"
            )
        fill = (
            self.extraction_fill(paths, store, index_of, open_paths)
            if fill is None
            else float(fill)
        )

        spec = self._encoder_spec(space, registry)
        request = self.counterpart_request(space)
        fingerprint = None

        if request is None:
            loaded = loading.load(spec, device)
        else:
            zoo = EncoderZoo(self.config)
            loaded, fingerprint = self._verify_counterpart_gate(
                space, spec, device, zoo
            )

        keyed = rows is not None and hasattr(loaded.embed, "set_row_ids")
        if rows is not None and len(rows) != len(paths):
            raise ValueError(
                f"rows has {len(rows)} entries for {len(paths)} frames"
            )
        if rows is not None and not keyed and hasattr(loaded.embed, "noise_mode"):
            raise SystemExit(
                f"{space} exposes a noise mode but no set_row_ids"
            )

        blocks = []
        for start in range(0, len(paths), batch):
            stop = min(start + batch, len(paths))
            prepared = [
                self.prepared(
                    pos,
                    open_paths[pos],
                    condition,
                    masked,
                    fill,
                    key=paths[pos],
                    frames=frames,
                )
                for pos in range(start, stop)
            ]
            if keyed:
                loaded.embed.set_row_ids([int(r) for r in rows[start:stop]])
            blocks.append(np.asarray(loaded.embed(prepared), dtype=np.float32))

        features = np.concatenate(blocks, axis=0)
        record = self.extraction_record(space, condition, spec, features, fill)

        if hasattr(loaded.embed, "noise_mode"):
            record["noise_keying"] = {
                "mode": getattr(loaded.embed, "noise_mode"),
                "row_ids_supplied": bool(keyed),
            }
        if request is not None:
            name, seed = request
            record["counterpart"] = {
                "encoder": name,
                "seed": seed,
                "spec_name": spec.name,
                "fingerprint": fingerprint,
                "registry_width": int(spec.dim),
            }
            if int(features.shape[1]) != int(spec.dim):
                raise SystemExit(
                    f"{space} produced width {features.shape[1]} != {spec.dim}"
                )
        return features, record

    def native_geometry(
        self,
        paths,
        scanner: np.ndarray,
        spec,
        per_scanner: int = 200,
    ) -> dict:
        """Median frame shape and anisotropic stretch per scanner."""
        from PIL import Image

        scanner = np.asarray(scanner)
        out = {}
        for name in sorted(set(scanner.tolist())):
            shapes = []
            for pos in np.flatnonzero(scanner == name)[:per_scanner]:
                with Image.open(paths[pos]) as handle:
                    shapes.append((handle.height, handle.width))
            height = float(np.median([s[0] for s in shapes]))
            width = float(np.median([s[1] for s in shapes]))
            stretch_x = spec.side / width
            stretch_y = spec.side / height
            out[name] = {
                "median_height": height,
                "median_width": width,
                "aspect_width_over_height": width / height,
                "stretch_to_model_square": {
                    "x": stretch_x,
                    "y": stretch_y,
                    "anisotropy_x_over_y": stretch_x / stretch_y,
                },
            }
        return out

    def extraction_record(
        self,
        space: str,
        condition: str,
        spec,
        features: np.ndarray,
        fill: float,
    ) -> dict:
        """Provenance record for a controlled extraction run."""
        return {
            "provenance": self.config.provenance(),
            "condition": condition,
            "space": space,
            "n_frames": int(features.shape[0]),
            "width": int(features.shape[1]),
            "model_input_side": int(spec.side),
            "model_transform": spec.transform.name,
            "shared_fill_constant": float(fill),
            "fill_stride": EXTRACTION_FILL_STRIDE,
            "square_window": self.b_square().describe(),
            "uncontrolled_limitation": (
                "Residual scanner decodability may be a sampling-density effect."
            ),
        }
