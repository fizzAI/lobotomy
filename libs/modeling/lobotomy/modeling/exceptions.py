from lobotomy.utils.exceptions import OLMoError


class OLMoUserError(OLMoError):
    pass


class OLMoCheckpointError(OLMoError):
    pass


class OLMoConfigurationError(OLMoError):
    pass


class OLMoCLIError(OLMoError):
    pass


class OLMoThreadError(OLMoError):
    pass
