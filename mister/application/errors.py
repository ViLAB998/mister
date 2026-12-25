class DataUnavailableError(RuntimeError):
    pass


class PlayerNotFoundError(LookupError):
    pass


class RoundNotFoundError(LookupError):
    pass


class InvalidRequestError(ValueError):
    def __init__(self, message: str, players: list[str] | None = None):
        super().__init__(message)
        self.players = players or []


class InvalidLineupError(InvalidRequestError):
    pass


class InvalidAuctionError(InvalidRequestError):
    pass
