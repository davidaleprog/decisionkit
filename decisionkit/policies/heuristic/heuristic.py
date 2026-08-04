class DummyPolicy:
    """A dummy policy that does nothing."""
    
    def __init__(self):
        pass
    
    def decide(self, *args, **kwargs):
        """Return None as a dummy decision."""
        return None
