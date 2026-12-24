"""
Model manager for resolving, caching, and downloading default SemDrift checkpoints.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from typing import Optional, Union

from semdrift.model.exceptions import ModelLoadError


DEFAULT_CACHE_DIR = Path.home() / ".cache" / "semdrift" / "models"
DEFAULT_REPO_ID = "Thunderb2314/semdrift-joint-encoder"
DEFAULT_FILENAME = "joint_encoder_checkpoint.pt"


class ModelManager:
    """Manages SemDrift model checkpoint resolution, caching, and downloading.

    Following the resolution flow:
        --checkpoint provided?
             │
      ┌──────┴──────┐
      │             │
     YES            NO
      │             │
    use supplied  ModelManager
     checkpoint         │
                        ▼
                  cached model?
                   /         \
                 yes         no
                  │           │
                load       download
    """

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        model_url: Optional[str] = None,
    ) -> None:
        raw_cache_dir = cache_dir or os.environ.get("SEM_DRIFT_CACHE_DIR")
        self.cache_dir = Path(raw_cache_dir) if raw_cache_dir else DEFAULT_CACHE_DIR
        self.repo_id = repo_id or os.environ.get("SEM_DRIFT_MODEL_REPO", DEFAULT_REPO_ID)
        self.filename = filename or os.environ.get("SEM_DRIFT_MODEL_FILENAME", DEFAULT_FILENAME)
        self.model_url = model_url or os.environ.get("SEM_DRIFT_MODEL_URL")

    @property
    def cached_checkpoint_path(self) -> Path:
        """Return the expected local path of the cached default checkpoint."""
        return self.cache_dir / self.filename

    @staticmethod
    def _is_valid_checkpoint_file(path: Path) -> bool:
        """Return True when path is an existing, non-empty regular file."""
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def is_cached(self) -> bool:
        """Check whether a valid default model checkpoint exists in the local cache."""
        return self._is_valid_checkpoint_file(self.cached_checkpoint_path)

    def download_default_checkpoint(self, progress: bool = True) -> Path:
        """Download the default SemDrift model checkpoint to local cache.

        Downloads into a temporary location in the cache directory, validates the
        downloaded file, and atomically replaces the destination checkpoint using
        ``os.replace()``. Existing valid checkpoints are preserved if downloading
        or validation fails.

        Args:
            progress: Whether to emit download status to stderr.

        Returns:
            Path to the downloaded checkpoint file.

        Raises:
            ModelLoadError: If downloading fails due to network, repository, or validation errors.
        """
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self.cached_checkpoint_path

        # If a direct download URL is specified
        if self.model_url:
            if progress:
                sys.stderr.write(f"Downloading default SemDrift model from {self.model_url}...\n")
            tmp_path: Optional[Path] = None
            try:
                import urllib.request

                fd, tmp_name = tempfile.mkstemp(
                    dir=self.cache_dir,
                    prefix=f".{dest_path.name}.",
                    suffix=".tmp",
                )
                os.close(fd)
                tmp_path = Path(tmp_name)

                urllib.request.urlretrieve(self.model_url, tmp_path)

                if not self._is_valid_checkpoint_file(tmp_path):
                    raise ValueError(f"Downloaded checkpoint file is empty or invalid: '{tmp_path}'")

                os.replace(tmp_path, dest_path)
                tmp_path = None
                return dest_path
            except Exception as exc:
                raise ModelLoadError(
                    message=f"Failed to download default model checkpoint from '{self.model_url}': {exc}",
                    checkpoint_path=str(dest_path),
                    cause=exc,
                ) from exc
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

        # Default: download via huggingface_hub
        if progress:
            sys.stderr.write(
                f"Downloading default SemDrift model '{self.filename}' from Hugging Face ({self.repo_id})...\n"
            )

        try:
            from huggingface_hub import hf_hub_download

            with tempfile.TemporaryDirectory(
                dir=self.cache_dir,
                prefix=f".{dest_path.name}.",
            ) as tmp_dir:
                downloaded = hf_hub_download(
                    repo_id=self.repo_id,
                    filename=self.filename,
                    local_dir=tmp_dir,
                )
                downloaded_path = Path(downloaded)

                if not self._is_valid_checkpoint_file(downloaded_path):
                    raise ValueError(
                        f"Downloaded checkpoint file is empty or invalid: '{downloaded_path}'"
                    )

                os.replace(downloaded_path, dest_path)
                return dest_path
        except Exception as exc:
            raise ModelLoadError(
                message=(
                    f"Failed to download default model checkpoint '{self.filename}' from "
                    f"Hugging Face repository '{self.repo_id}': {exc}. "
                    f"You can specify a local checkpoint with --checkpoint <path>."
                ),
                checkpoint_path=str(dest_path),
                cause=exc,
            ) from exc

    def get_default_checkpoint(self, download_if_missing: bool = True) -> Path:
        """Get the default model checkpoint path, downloading if not cached.

        Args:
            download_if_missing: If True, downloads the model if it is not cached.

        Returns:
            Path to the cached or downloaded checkpoint.

        Raises:
            ModelLoadError: If checkpoint is missing and download_if_missing is False,
                           or if download fails.
        """
        if self.is_cached():
            return self.cached_checkpoint_path

        if not download_if_missing:
            raise ModelLoadError(
                message=f"Default model checkpoint not found in cache: {self.cached_checkpoint_path}",
                checkpoint_path=str(self.cached_checkpoint_path),
            )

        return self.download_default_checkpoint()

    def resolve_checkpoint(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Resolve the active checkpoint path following the decision flow:

        If checkpoint_path is provided:
            Returns Path(checkpoint_path).
        If checkpoint_path is None:
            Checks if model is cached:
                If cached -> returns cached checkpoint path.
                If not cached -> downloads model to cache and returns path.

        Args:
            checkpoint_path: Optional user-supplied checkpoint path.

        Returns:
            Resolved Path to the checkpoint file to load.
        """
        if checkpoint_path is not None:
            return Path(checkpoint_path)

        return self.get_default_checkpoint(download_if_missing=True)
