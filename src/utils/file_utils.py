"""File I/O utilities."""

import json
import pickle
import torch
import logging
import pandas as pd
from typing import Any, Dict, List, Union, Optional
from pathlib import Path
import gzip

logger = logging.getLogger(__name__)


def save_json(data: Any, filepath: Union[str, Path], indent: int = 2, compress: bool = False):
    """
    Save data to JSON file.

    Args:
        data: Data to save
        filepath: Path to save file
        indent: JSON indentation
        compress: Whether to compress with gzip
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if compress:
        filepath = filepath.with_suffix(filepath.suffix + '.gz')

    try:
        if compress:
            with gzip.open(filepath, 'wt', encoding='utf-8') as f:
                json.dump(data, f, indent=indent, default=_json_serializer)
        else:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=indent, default=_json_serializer)

        logger.info(f"Data saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving JSON to {filepath}: {e}")
        raise


def load_json(filepath: Union[str, Path]) -> Any:
    """
    Load data from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Loaded data
    """
    filepath = Path(filepath)

    if not filepath.exists():
        # Try with .gz extension
        gz_filepath = filepath.with_suffix(filepath.suffix + '.gz')
        if gz_filepath.exists():
            filepath = gz_filepath

    try:
        if filepath.suffix == '.gz':
            with gzip.open(filepath, 'rt', encoding='utf-8') as f:
                data = json.load(f)
        else:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

        logger.info(f"Data loaded from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Error loading JSON from {filepath}: {e}")
        raise


def save_pickle(data: Any, filepath: Union[str, Path], compress: bool = False):
    """
    Save data to pickle file.

    Args:
        data: Data to save
        filepath: Path to save file
        compress: Whether to compress with gzip
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if compress:
        filepath = filepath.with_suffix(filepath.suffix + '.gz')

    try:
        if compress:
            with gzip.open(filepath, 'wb') as f:
                pickle.dump(data, f)
        else:
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)

        logger.info(f"Data saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving pickle to {filepath}: {e}")
        raise


def load_pickle(filepath: Union[str, Path]) -> Any:
    """
    Load data from pickle file.

    Args:
        filepath: Path to pickle file

    Returns:
        Loaded data
    """
    filepath = Path(filepath)

    if not filepath.exists():
        # Try with .gz extension
        gz_filepath = filepath.with_suffix(filepath.suffix + '.gz')
        if gz_filepath.exists():
            filepath = gz_filepath

    try:
        if filepath.suffix == '.gz':
            with gzip.open(filepath, 'rb') as f:
                data = pickle.load(f)
        else:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

        logger.info(f"Data loaded from {filepath}")
        return data
    except Exception as e:
        logger.error(f"Error loading pickle from {filepath}: {e}")
        raise


def save_torch_tensor(tensor: torch.Tensor, filepath: Union[str, Path]):
    """
    Save PyTorch tensor to file.

    Args:
        tensor: Tensor to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    try:
        torch.save(tensor, filepath)
        logger.info(f"Tensor saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving tensor to {filepath}: {e}")
        raise


def load_torch_tensor(filepath: Union[str, Path], device: str = 'cpu') -> torch.Tensor:
    """
    Load PyTorch tensor from file.

    Args:
        filepath: Path to tensor file
        device: Device to load tensor to

    Returns:
        Loaded tensor
    """
    filepath = Path(filepath)

    try:
        tensor = torch.load(filepath, map_location=device)
        logger.info(f"Tensor loaded from {filepath}")
        return tensor
    except Exception as e:
        logger.error(f"Error loading tensor from {filepath}: {e}")
        raise


def save_csv(data: Union[pd.DataFrame, List[Dict]], filepath: Union[str, Path], **kwargs):
    """
    Save data to CSV file.

    Args:
        data: DataFrame or list of dictionaries
        filepath: Path to save file
        **kwargs: Additional arguments for pandas.to_csv
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    try:
        if isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = data

        df.to_csv(filepath, index=False, **kwargs)
        logger.info(f"CSV saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving CSV to {filepath}: {e}")
        raise


def load_csv(filepath: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    Load CSV file as DataFrame.

    Args:
        filepath: Path to CSV file
        **kwargs: Additional arguments for pandas.read_csv

    Returns:
        Loaded DataFrame
    """
    filepath = Path(filepath)

    try:
        df = pd.read_csv(filepath, **kwargs)
        logger.info(f"CSV loaded from {filepath}")
        return df
    except Exception as e:
        logger.error(f"Error loading CSV from {filepath}: {e}")
        raise


def ensure_directory(directory: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        directory: Directory path

    Returns:
        Path object
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def list_files(directory: Union[str, Path], pattern: str = "*", recursive: bool = False) -> List[Path]:
    """
    List files in directory matching pattern.

    Args:
        directory: Directory to search
        pattern: File pattern (glob style)
        recursive: Whether to search recursively

    Returns:
        List of matching file paths
    """
    directory = Path(directory)

    if not directory.exists():
        logger.warning(f"Directory {directory} does not exist")
        return []

    if recursive:
        files = list(directory.rglob(pattern))
    else:
        files = list(directory.glob(pattern))

    return [f for f in files if f.is_file()]


def get_file_size(filepath: Union[str, Path]) -> int:
    """
    Get file size in bytes.

    Args:
        filepath: Path to file

    Returns:
        File size in bytes
    """
    filepath = Path(filepath)
    if filepath.exists():
        return filepath.stat().st_size
    return 0


def copy_file(src: Union[str, Path], dst: Union[str, Path]):
    """
    Copy file from source to destination.

    Args:
        src: Source file path
        dst: Destination file path
    """
    import shutil

    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        shutil.copy2(src, dst)
        logger.info(f"File copied from {src} to {dst}")
    except Exception as e:
        logger.error(f"Error copying file from {src} to {dst}: {e}")
        raise


def move_file(src: Union[str, Path], dst: Union[str, Path]):
    """
    Move file from source to destination.

    Args:
        src: Source file path
        dst: Destination file path
    """
    import shutil

    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        shutil.move(str(src), str(dst))
        logger.info(f"File moved from {src} to {dst}")
    except Exception as e:
        logger.error(f"Error moving file from {src} to {dst}: {e}")
        raise


def delete_file(filepath: Union[str, Path]):
    """
    Delete file.

    Args:
        filepath: Path to file to delete
    """
    filepath = Path(filepath)

    try:
        if filepath.exists():
            filepath.unlink()
            logger.info(f"File deleted: {filepath}")
        else:
            logger.warning(f"File not found: {filepath}")
    except Exception as e:
        logger.error(f"Error deleting file {filepath}: {e}")
        raise


def clean_directory(directory: Union[str, Path], pattern: str = "*"):
    """
    Clean directory by removing files matching pattern.

    Args:
        directory: Directory to clean
        pattern: File pattern to match for deletion
    """
    directory = Path(directory)

    if not directory.exists():
        logger.warning(f"Directory {directory} does not exist")
        return

    files_to_delete = list_files(directory, pattern)

    for file_path in files_to_delete:
        try:
            file_path.unlink()
            logger.info(f"Deleted: {file_path}")
        except Exception as e:
            logger.error(f"Error deleting {file_path}: {e}")

    logger.info(f"Cleaned {len(files_to_delete)} files from {directory}")


def _json_serializer(obj):
    """JSON serializer for objects not serializable by default json code."""
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    elif hasattr(obj, '__dict__'):
        return obj.__dict__
    elif hasattr(obj, 'isoformat'):  # datetime objects
        return obj.isoformat()
    elif isinstance(obj, Path):
        return str(obj)
    else:
        return str(obj)


class FileManager:
    """Manages file operations for the toolkit."""

    def __init__(self, base_path: Union[str, Path]):
        """
        Initialize file manager.

        Args:
            base_path: Base path for all file operations
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    def get_path(self, *args) -> Path:
        """
        Get path relative to base path.

        Args:
            *args: Path components

        Returns:
            Full path
        """
        return self.base_path.joinpath(*args)

    def save(self, data: Any, filename: str, format: str = 'json', **kwargs):
        """
        Save data to file.

        Args:
            data: Data to save
            filename: Filename
            format: File format ('json', 'pickle', 'csv', 'tensor')
            **kwargs: Additional arguments for save functions
        """
        filepath = self.get_path(filename)

        if format == 'json':
            save_json(data, filepath, **kwargs)
        elif format == 'pickle':
            save_pickle(data, filepath, **kwargs)
        elif format == 'csv':
            save_csv(data, filepath, **kwargs)
        elif format == 'tensor':
            save_torch_tensor(data, filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def load(self, filename: str, format: str = 'json', **kwargs) -> Any:
        """
        Load data from file.

        Args:
            filename: Filename
            format: File format ('json', 'pickle', 'csv', 'tensor')
            **kwargs: Additional arguments for load functions

        Returns:
            Loaded data
        """
        filepath = self.get_path(filename)

        if format == 'json':
            return load_json(filepath)
        elif format == 'pickle':
            return load_pickle(filepath)
        elif format == 'csv':
            return load_csv(filepath, **kwargs)
        elif format == 'tensor':
            return load_torch_tensor(filepath, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def exists(self, filename: str) -> bool:
        """
        Check if file exists.

        Args:
            filename: Filename

        Returns:
            True if file exists
        """
        return self.get_path(filename).exists()

    def list_files(self, pattern: str = "*", recursive: bool = False) -> List[Path]:
        """
        List files in base directory.

        Args:
            pattern: File pattern
            recursive: Whether to search recursively

        Returns:
            List of file paths
        """
        return list_files(self.base_path, pattern, recursive)