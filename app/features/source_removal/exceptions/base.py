# Path: app/features/source_removal/exceptions/base.py

class SourceRemovalError(Exception):
    """
    The Root Exception for the Source Removal feature.
    All other source removal exceptions inherit from this.
    """
    def __init__(self, message: str, original_exception: Exception = None):
        super().__init__(message)
        self.original_exception = original_exception
