# src/utils.py
import os


def make_unique_folder(folder_path: str) -> str:
    """
    Return a folder path that does not already exist.
    If folder_path exists, appends '-copy', '-copy-2', '-copy-3', etc.
    until a free name is found, then creates and returns it.

    Usage:
        folder_path = make_unique_folder(folder_dir + chip_no)
    """
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        return folder_path

    candidate = folder_path + '-copy'
    counter = 2
    while os.path.exists(candidate):
        candidate = folder_path + f'-copy-{counter}'
        counter += 1

    os.makedirs(candidate)
    print(f"Folder '{folder_path}' already exists. Using '{candidate}' instead.")
    return candidate
