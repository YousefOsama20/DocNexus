from helpers.config import get_settings, Settings
import os
import random
import string

class BaseController:
    
    """Provide shared settings and storage paths for backend controllers.

    Attributes:
        app_settings: Application settings loaded for this instance.
        base_dir: Absolute path to the application source directory.
        files_dir: Root directory for project uploads.
    """
    def __init__(self):

        """Load application settings and derive the upload storage root.

        Raises:
            ValidationError: If required application settings are missing or invalid.
        """
        self.app_settings = get_settings()
        
        self.base_dir = os.path.dirname( os.path.dirname(__file__) )
        self.files_dir = os.path.join(
            self.base_dir,
            "assets/files"
        )
        
    def generate_random_string(self, length: int=12):
        """Generate a lowercase alphanumeric suffix for file names.

        Args:
            length: Number of characters to draw.

        Returns:
            A string drawn from lowercase ASCII letters and digits.

        Notes:
            Uses the standard pseudorandom generator and is intended for naming.
        """
        return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))
