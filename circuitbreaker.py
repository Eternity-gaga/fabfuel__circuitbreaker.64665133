from asyncio import iscoroutinefunction
from datetime import datetime, timedelta, timezone
from functools import wraps
from inspect import isgeneratorfunction, isasyncgenfunction, isclass
from math import ceil, floor
from time import monotonic
from typing import AnyStr, Iterable

STRING_TYPES = (bytes, str)
STATE_CLOSED = 'closed'
STATE_OPEN = 'open'
STATE_HALF_OPEN = 'half_open'


def in_exception_list(*exc_types):
    """Build a predicate function that checks if an exception is a subtype from a list"""

    def matches_types(thrown_type, _):
        return issubclass(thrown_type, exc_types)

    return matches_types


def build_failure_predicate(expected_exception):
    """ Build a failure predicate_function.
          The returned function has the signature (Type[Exception], Exception) -> bool.
          Return value True indicates a failure in the underlying function.

        :param expected_exception: either an type of Exception, iterable of Exception types, or a predicate function.

          If an Exception type or iterable of Exception types, the failure predicate will return True when a thrown
          exception type matches one of the provided types.

          If a predicate function, it will just be returned as is.

         :return: callable (Type[Exception], Exception) -> bool
    """

    if isclass(expected_exception) and issubclass(expected_exception, Exception):
        failure_predicate = in_exception_list(expected_exception)
    else:
        try:
            # Check for an iterable of Exception types
            iter(expected_exception)

            # guard against a surprise later
            if isinstance(expected_exception, STRING_TYPES):
                raise ValueError("expected_exception cannot be a string. Did you mean name?")
            failure_predicate = in_exception_list(*expected_exception)
        except TypeError:
            # not iterable. guess that it's a predicate function
            if not callable(expected_exception) or isclass(expected_exception):
                raise ValueError("expected_exception does not look like a predicate")
            failure_predicate = expected_exception
    return failure_predicate


class CircuitBreaker(object):
    FAILURE_THRESHOLD = 5
    RECOVERY_TIMEOUT = 30
    EXPECTED_EXCEPTION = Exception
    FALLBACK_FUNCTION = None

    def __init__(self, failure_threshold=None, recovery_timeout=None,
        expected_exception=None, name=None, fallback_function=None):
        self._failure_count = 0
        self._state = STATE_CLOSED
        self._last_failure = None
        self._opened_at = None
        self._name = name or id(self)
        self._failure_threshold = failure_threshold or self.FAILURE_THRESHOLD
        self._recovery_timeout = recovery_timeout or self.RECOVERY_TIMEOUT
        self._expected_exception = build_failure_predicate(
            expected_exception or self.EXPECTED_EXCEPTION)
        self._fallback_function = fallback_function or self.FALLBACK_FUNCTION
        CircuitBreakerMonitor.register(self)

    def __call__(self, wrapped):
        return self.decorate(wrapped)

    def __enter__(self):
        if self.opened and self.open_remaining > 0:
            if self._fallback_function:
                return self._fallback_function
            raise CircuitBreakerError(self)
        return self

    def __exit__(self, exc_type, exc_value, _traceback):
        if exc_type is None:
            return
        if self._expected_exception(exc_type, exc_value):
            self.__call_failed()
        return False

    def decorate(self, function):
        if iscoroutinefunction(function):
            return self._decorate_async(function)
        elif isgeneratorfunction(function) or isasyncgenfunction(function):
            if isasyncgenfunction(function):
                return self._decorate_async_generator(function)
            return self._decorate_generator(function)
        return self._decorate_sync(function)

    def _decorate_sync(self, function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with self:
                return function(*args, **kwargs)
        return wrapper

    def _decorate_async(self, function):
        @wraps(function)
        async def wrapper(*args, **kwargs):
            with self:
                return await function(*args, **kwargs)
        return wrapper

    def call(self, func, *args, **kwargs):
        with self:
            return func(*args, **kwargs)

    def call_generator(self, func, *args, **kwargs):
        with self:
            yield from func(*args, **kwargs)

    async def call_async(self, func, *args, **kwargs):
        with self:
            return await func(*args, **kwargs)

    async def call_async_generator(self, func, *args, **kwargs):
        with self:
            async for el in func(*args, **kwargs):
                yield el

    def reset(self):
        self._state = STATE_CLOSED
        self._failure_count = 0
        self._last_failure = None
        self._opened_at = None

    def __call_failed(self):
        self._failure_count += 1
        self._last_failure = datetime.now(timezone.utc)
        if self._failure_count >= self._failure_threshold:
            self._state = STATE_OPEN
            self._opened_at = self._last_failure

    @property
    def state(self):
        if self._state == STATE_OPEN and self.open_remaining <= 0:
            self._state = STATE_HALF_OPEN
        return self._state

    @property
    def open_until(self):
        if self._opened_at is None:
            return None
        return self._opened_at + timedelta(seconds=self._recovery_timeout)

    @property
    def open_remaining(self):
        if self._opened_at is None:
            return 0
        remaining = (self.open_until - datetime.now(timezone.utc)).total_seconds()
        return max(0, remaining)

    @property
    def failure_count(self):
        return self._failure_count

    @property
    def closed(self):
        return self.state == STATE_CLOSED

    @property
    def opened(self):
        return self.state == STATE_OPEN

    @property
    def name(self):
        return self._name

    @property
    def last_failure(self):
        return self._last_failure

    @property
    def fallback_function(self):
        return self._fallback_function

    def __str__(self, *args, **kwargs):
        return f'CircuitBreaker[{self.name}](state={self.state}, failures={self.failure_count})'


class CircuitBreakerError(Exception):
    def __init__(self, circuit_breaker, *args, **kwargs):
        """
        :param circuit_breaker:
        :param args:
        :param kwargs:
        :return:
        """
        super(CircuitBreakerError, self).__init__(*args, **kwargs)
        self._circuit_breaker = circuit_breaker

    def __str__(self, *args, **kwargs):
        return 'Circuit "%s" OPEN until %s (%d failures, %d sec remaining) (last_failure: %r)' % (
            self._circuit_breaker.name,
            self._circuit_breaker.open_until,
            self._circuit_breaker.failure_count,
            round(self._circuit_breaker.open_remaining),
            self._circuit_breaker.last_failure,
        )


class CircuitBreakerMonitor(object):
    circuit_breakers = {}

    @classmethod
    def register(cls, circuit_breaker):
        cls.circuit_breakers[circuit_breaker.name] = circuit_breaker

    @classmethod
    def all_closed(cls) -> bool:
        return len(list(cls.get_open())) == 0

    @classmethod
    def get_circuits(cls) -> Iterable[CircuitBreaker]:
        return cls.circuit_breakers.values()

    @classmethod
    def get(cls, name: AnyStr) -> CircuitBreaker:
        return cls.circuit_breakers.get(name)

    @classmethod
    def get_open(cls) -> Iterable[CircuitBreaker]:
        for circuit in cls.get_circuits():
            if circuit.opened:
                yield circuit

    @classmethod
    def get_closed(cls) -> Iterable[CircuitBreaker]:
        for circuit in cls.get_circuits():
            if circuit.closed:
                yield circuit


def circuit(failure_threshold=None,
            recovery_timeout=None,
            expected_exception=None,
            name=None,
            fallback_function=None,
            cls=CircuitBreaker):
    # if the decorator is used without parameters, the
    # wrapped function is provided as first argument
    if callable(failure_threshold):
        return cls().decorate(failure_threshold)
    else:
        return cls(
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
            expected_exception=expected_exception,
            name=name,
            fallback_function=fallback_function)
