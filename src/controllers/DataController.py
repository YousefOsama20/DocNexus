import logging
import os
import re

from fastapi import UploadFile

from models import ProcessingEnumGroup, ResponseSignal

from .BaseController import BaseController
from .ProjectController import ProjectController


logger = logging.getLogger(f"docnexus.{__name__}")


class DataController(BaseController):
    
    def __init__(self):
        super().__init__()
        self.size_scale = 1048576 # convert MB to bytes

    def validate_uploaded_file(self, file: UploadFile):
        accepted, signal = self.validate_file(file.content_type, file.size)
        logger.debug(
            "Upload validation content_type=%r size_bytes=%s accepted=%s result=%s",
            file.content_type, file.size, accepted, signal,
        )
        return accepted, signal

    def validate_file(self, content_type: str | None, size: int | None) -> tuple[bool, str]:
        if content_type not in self.app_settings.FILE_ALLOWED_TYPES:
            return False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value

        if size is not None and size > self.app_settings.FILE_MAX_SIZE * self.size_scale:
            return False, ResponseSignal.FILE_SIZE_EXCEEDED.value

        return True, ResponseSignal.FILE_VALIDATED_SUCCESS.value

    def generate_unique_filepath(self, orig_file_name: str, project_id: str):

        random_key = self.generate_random_string()
        project_path = ProjectController().get_project_path(project_id=project_id)

        cleaned_file_name = self.get_clean_file_name(
            orig_file_name=orig_file_name
        )

        file_id = random_key + "_" + cleaned_file_name
        extension = os.path.splitext(file_id)[-1]
        folder = ProcessingEnumGroup.folder_for_extension(extension)
        extension_path = os.path.join(project_path, folder)
        os.makedirs(extension_path, exist_ok=True)

        new_file_path = os.path.join(extension_path, file_id)

        while os.path.exists(new_file_path):
            random_key = self.generate_random_string()
            file_id = random_key + "_" + cleaned_file_name
            new_file_path = os.path.join(extension_path, file_id)

        logger.debug(
            "Upload destination assigned project_id=%r file_id=%r folder=%r",
            project_id, file_id, folder,
        )
        return new_file_path, file_id

    def get_clean_file_name(self, orig_file_name: str):

        # remove any special characters, except underscore and .
        cleaned_file_name = re.sub(r'[^\w.]', '', orig_file_name.strip())

        # replace spaces with underscore
        cleaned_file_name = cleaned_file_name.replace(" ", "_")

        return cleaned_file_name


