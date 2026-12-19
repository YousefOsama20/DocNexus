from .BaseController import BaseController
from fastapi import UploadFile
from models import ResponseSignal
import os

class ProjectController(BaseController):
    
    """Resolve and create project directories under the upload storage root."""
    def __init__(self):
        """Initialize shared settings and upload storage paths.

        Raises:
            ValidationError: If required application settings are missing or invalid.
        """
        super().__init__()

    def get_project_path(self, project_id: str):
        """Resolve a project directory and create it if absent.

        Args:
            project_id: Identifier joined to the upload storage root.

        Returns:
            The resolved storage path as a string.

        Raises:
            OSError: If the directory cannot be created.

        Notes:
            The identifier is joined directly to the storage root. Callers are
            responsible for any path or authorization checks.
        """
        project_dir = os.path.join(
            self.files_dir,
            project_id
        )

        if not os.path.exists(project_dir):
            os.makedirs(project_dir)

        return project_dir

    
