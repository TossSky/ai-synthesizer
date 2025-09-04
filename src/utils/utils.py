import asyncio
import base64
import io
from time import time
from typing import Any, Callable, Dict, Self, Tuple

import torch
import torchaudio
import yaml

BINS_PER_OCTAVE = 1  # allows to shift always on next octave
PIANO_ROLL = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class Config:
    def __init__(self, config_dict: Dict[str, Any]):
        """
        Creates a configuration object from a nested dictionary.

        Parameters:
        - config_dict (dict): The nested dictionary containing configuration attributes.

        Example:
        config_dict = {'audio': {'sample_rate': 32000, 'format': 'wav'}}
        config = Config(config_dict)
        print(config.audio.sample_rate)  # Accessing attributes

        """
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    @staticmethod
    def from_file(config_path: str) -> Self:
        """
        Loads configuration settings from a YAML file.

        Parameters:
        - config_path (str, optional): The path to the YAML configuration file.

        Returns:
        - Config: An instance of the Config class containing the loaded configuration settings.
        """
        with open(config_path, "r") as file:
            settings = yaml.safe_load(file)
        return Config(settings)


def _convert_mono_to_stereo(waveform: torch.Tensor):
    return waveform.repeat(2, 1)


def _calculate_octave_distance(target_octave: int, expected_octave: int) -> int:
    """
    Calculate the distance between a target octave and an expected octave.

    Parameters:
    - target_octave (int): The octave of the target.
    - expected_octave (int): The expected octave.

    Returns:
    - int: The distance between the target octave and the expected octave.
    """
    octave_distance = target_octave - expected_octave
    return octave_distance


def _calculate_forced_shifting(
    args, real_note: str, real_octave: int, default_note: str = "C", default_octave: int = 4
) -> Tuple[int, int, int]:
    """
    Calculates forced shifting based on the provided arguments and musical note information.

    Parameters:
    - args (Config): Configuration object with arguments.
    - real_note (str): The real musical note.
    - real_octave (int): The real musical octave.
    - default_note (str, optional): The default musical note. Defaults to "C".
    - default_octave (int, optional): The default musical octave. Defaults to 4.

    Returns:
    - shifted_steps (int): The calculated number of shifted steps (every note).
    - octave_difference (int): The difference in octaves between default and real notes.
    - note_difference (int): The difference in note indices between default and real notes.
    """
    octave_difference: int = (default_octave - real_octave) * args.shifting.steps_per_octave
    note_difference: int = PIANO_ROLL.index(default_note) - PIANO_ROLL.index(real_note)
    shifted_steps: int = octave_difference + note_difference

    return shifted_steps, octave_difference, note_difference


def _shift_notes_by_standard_octaves(args, tensors: torch.Tensor, target_octave: int) -> torch.Tensor:
    """
    Move notes in the input tensors to the specified target octave.

    If the target octave is the same as the model's octave, the input tensors are returned unchanged.

    Parameters:
    - args: Arguments containing model and audio configurations.
    - tensors (torch.Tensor): Input tensors representing audio data.
    - target_octave (int): The target octave to which the notes will be shifted.

    Returns:
    - torch.Tensor: Tensors with notes shifted to the target octave.
    """
    mono_mode = True
    if tensors.shape[0] == 2:
        mono_mode = False

    if target_octave == args.model.model_octave:
        shifted_tensors = tensors
    else:
        distance = _calculate_octave_distance(target_octave, args.model.model_octave)
        shifted_tensors = torchaudio.functional.pitch_shift(
            waveform=tensors,
            sample_rate=args.audio.sample_rate,
            n_steps=distance,
            n_fft=args.shifting.n_fft,
            bins_per_octave=BINS_PER_OCTAVE,
        )
    if mono_mode:
        shifted_tensors = _convert_mono_to_stereo(shifted_tensors)
    return shifted_tensors


def _shift_notes_by_custom_steps(
    args, tensors: torch.Tensor, real_note: str, real_octave: int, correct_note: str, correct_octave: int
) -> torch.Tensor:
    """
    Move notes in the input tensors to correct them based on the provided arguments and musical note information.

    Parameters:
    - args (Config): Configuration object with arguments.
    - tensors (torch.Tensor): Input data representing musical notes.
    - real_note (str): The actual musical note.
    - real_octave (int): The actual musical octave.
    - correct_note (str): The correct musical note.
    - correct_octave (int): The correct musical octave.

    Returns:
    - shifted_tensors (torch.Tensor): The tensors after moving notes, either shifted or original.
    """
    # Calculate the necessary pitch shifting to correct the notes
    shifted_steps, _, _ = _calculate_forced_shifting(args, real_note, real_octave, correct_note, correct_octave)

    # Check if pitch shifting is required
    if shifted_steps != 0:
        # Apply pitch shifting to correct the notes
        shifted_tensors = torchaudio.functional.pitch_shift(
            tensors,
            args.audio.sample_rate,
            n_steps=shifted_steps,
            n_fft=args.shifting.n_fft,
            bins_per_octave=args.shifting.steps_per_octave,
        )
        return shifted_tensors  # Return the corrected tensors
    return tensors  # No pitch shifting required; return the original tensors


def _convert_tensors(
    args: Config, bytes_dict: Dict[str, bytes], shifted_tensors: torch.Tensor, octave: int, audio_format: str, sr: int
) -> None:
    """
    Convert and save the shifted tensors to the specified audio format.

    Parameters:
    - args (Config): Configuration object with arguments.
    - bytes_dict (Dict[str, bytes]): Dictionary containing additional bytes information.
    - shifted_tensors (torchaudio.Tensor): Shifted audio tensors.
    - octave (int): The octave of the audio.
    - audio_format (str): The desired audio format ("mp3", "wav", "ogg", or "flac").
    - sr (int): The sample rate of the audio.

    Returns:
    None
    """
    buffer_back = io.BytesIO()

    if audio_format == "mp3":
        audio_settings = args.audio.mp3_setting
        torchaudio.backend.sox_io_backend.save(
            buffer_back, shifted_tensors, sr, format=audio_format, compression=audio_settings.mp3_compression
        )
    elif audio_format == "wav":
        audio_settings = args.audio.wav_settings
        torchaudio.save(
            buffer_back,
            shifted_tensors,
            sr,
            format=audio_format,
            encoding=audio_settings.wav_encoding,
            bits_per_sample=audio_settings.wav_bits_per_sample,
        )
    elif audio_format == "ogg":
        audio_settings = args.audio.ogg_format
        torchaudio.backend.sox_io_backend.save(
            buffer_back, shifted_tensors, sr, format=audio_format, compression=audio_settings.ogg_compression
        )
    elif audio_format == "flac":
        audio_settings = args.audio.flac_format
        torchaudio.backend.sox_io_backend.save(
            buffer_back, shifted_tensors, sr, format=audio_format, compression=audio_settings.flac_compression
        )
    else:
        raise ValueError(f"The format {audio_format} is not supported!")

    buffer_back.seek(0)
    bytes_dict[f"{args.model.model_note}{octave}"] = buffer_back.getvalue()


def get_piano_roll(args: Config, tensors: torch.Tensor) -> Dict[str, bytes]:
    """
    Process the input tensors to generate piano rolls for different octaves and save them
    in the specified audio format.

    Parameters:
    - args (Config): Configuration object with arguments.
    - tensors (torch.Tensor): Input data representing musical notes.

    Returns:
    - bytes_dict (Dict[str, bytes]):
    Dictionary containing the processed audio bytes for different octaves.
    """
    bytes_dict = {}
    output_format, sr = args.audio.format, args.audio.sample_rate
    real_note, real_octave = args.model.model_note, args.model.model_octave  # identify_note(tensors)
    minimum_octave = args.shifting.minimum_octave
    maximum_octave = args.shifting.maximum_octave

    for octave in range(minimum_octave, maximum_octave + 1):
        if args.use_autoshift:
            shifted_tensors = _shift_notes_by_standard_octaves(args, tensors, target_octave=octave)
        else:
            shifted_tensors = _shift_notes_by_custom_steps(
                args, tensors, real_note, real_octave, correct_note=args.model.model_note, correct_octave=octave
            )

        _convert_tensors(args, bytes_dict, shifted_tensors, octave, sr=sr, audio_format=output_format)
    return bytes_dict


def encode_audio_bytes(audio_bytes_dict):
    """
    Encodes audio byte data into base64 format and returns a dictionary.

    Args:
        audio_bytes_dict (dict): A dictionary where keys represent musical notes and values are audio byte data.

    Returns:
        dict: A dictionary where each value is encoded in base64 format.

    Raises:
        TypeError: If audio_bytes_dict is not a dictionary.
    """
    if not isinstance(audio_bytes_dict, dict):
        raise TypeError("Expected audio_bytes_dict to be a dictionary.")

    encoded_audio_data = {
        note: base64.b64encode(audio_bytes).decode("utf-8") for note, audio_bytes in audio_bytes_dict.items()
    }

    return encoded_audio_data


def elapsed_time(func: Callable) -> Callable[..., Tuple[Any, float]]:
    async def wrapper(*args, **kwargs):
        start_time = time()
        if asyncio.iscoroutinefunction(func):
            result = await func(*args, **kwargs)
        else:
            result = func(*args, **kwargs)
        end_time = time()
        return result, end_time - start_time

    return wrapper
