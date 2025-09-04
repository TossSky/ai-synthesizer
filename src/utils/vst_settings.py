import ast
import json

DELAY_BEAT = {
    "1/32": 1,
    "1/16": 2,
    "3/32": 3,
    "1/8": 4,
    "3/16": 5,
    "1/4": 6,
    "3/8": 7,
    "2/4": 8,
    "3/4": 9,
    "4/4": 10,
    "6/4": 11,
    "8/4": 12,
    "12/4": 13,
    "16/4": 14,
    "32/4": 15,
    "64/4": 16,
}


def replace_delay_beat_values(vst_settings_dict: dict, ratio: dict):
    """
    Replaces a fractional value with a numeric value using a conditional relationship.

    Args:
        vst_settings_dict (dict): Dictionary with vst settings
        ratio (dict): Relationship between fractional values and numbers (set DELAY_BEAT)
    Returns:
        dict: Changed dictionary with settings
    """
    if "Delay Beat" in vst_settings_dict.keys():
        if vst_settings_dict["Delay Beat"] in ratio.keys():
            vst_settings_dict["Delay Beat"] = ratio[vst_settings_dict["Delay Beat"]]
        else:
            del vst_settings_dict["Delay Beat"]
    return vst_settings_dict


def _separate_titles(input_str):
    """
    Process a string to separate concatenated words by inserting a space between them.

    Args:
        input_str (str): The input string to process.

    Returns:
        str: The modified string with concatenated words separated by a space.
    """
    result = []
    i = 0
    while i < len(input_str):
        result.append(input_str[i])
        if i < len(input_str) - 1 and input_str[i].islower() and input_str[i + 1].isupper():
            result.append(" ")
        i += 1
    return "".join(result)


def _replace_boolean_values(string_dictionary: str):
    """
    Replaces boolean values with capitalized values
    """
    string_dictionary = string_dictionary.replace("true", "True")
    string_dictionary = string_dictionary.replace("false", "False")
    return string_dictionary


def _process_string(string_dictionary: str):
    """
    Replaces boolean values with capitalized values, converting the string to a dictionary.

    - string_dictionary: raw string as a dictionary

    return: dictionary
    """
    string_dictionary = _replace_boolean_values(string_dictionary)
    string_dictionary = _separate_titles(string_dictionary)
    try:
        dictionary = ast.literal_eval(string_dictionary)
    except Exception as _:
        dictionary = {}
    return dictionary


def _flatten_dict(settings_dictionary, parent_key="", sep=" "):
    """
    Aligns a two-level dictionary into a single-level one.

    - settings_dictionary: a dictionary with correct values

    return: dictionary
    """
    items = {}
    for key, value in settings_dictionary.items():
        new_key = parent_key + sep + key if parent_key else key
        if isinstance(value, dict):
            items.update(_flatten_dict(value, new_key, sep=sep))
        else:
            items[new_key] = value
    return items


def check_the_dictionary_form(vst_settings_from_gpt: str):
    """
    Converts the input data into a string dictionary of the desired type.

    - vst_settings_from_gpt: raw string as a dictionary

    return: processed string as a dictionary
    """
    vst_dict = _process_string(vst_settings_from_gpt)
    aligned_dictionary = _flatten_dict(vst_dict)
    vst_settings_dict = replace_delay_beat_values(aligned_dictionary, ratio=DELAY_BEAT)
    return json.dumps(vst_settings_dict)
