"""Constants for the Octopus Energy Italy integration."""

DOMAIN = "octopus_energy_it"

CONF_EMAIL = "email"
CONF_PASSWORD = "password"  # nosec B105 — config key name, not a hardcoded credential
CONF_HOUSE_POWER_SENSOR = "house_power_sensor"

# Intelligent Octopus discount on the energy price of smart charges, in %.
# Kept in the entry options and set with a number entity; the API does not
# expose it (30 % in the July 2026 rules).
CONF_SMART_CHARGING_DISCOUNT = "smart_charging_discount"
DEFAULT_SMART_CHARGING_DISCOUNT = 30

# Planned dispatches shorter than this (minutes) are ignored by the
# dispatching binary sensor and the dispatch sensors. Entry option, set with a
# number entity; 0 keeps every dispatch.
CONF_MIN_DISPATCH_MINUTES = "min_dispatch_minutes"
DEFAULT_MIN_DISPATCH_MINUTES = 0

# Fast polling cycle (devices and planned dispatches); the account, tariffs
# and readings are refreshed less often, see octopus_energy_it.py.
UPDATE_INTERVAL = 30  # seconds

# Token management
TOKEN_REFRESH_MARGIN = (
    300  # Refresh token if less than 300 seconds (5 minutes) remaining
)
TOKEN_AUTO_REFRESH_INTERVAL = 50 * 60  # Auto refresh token every 50 minutes

# Login retry settings
LOGIN_RETRIES = 5
LOGIN_INITIAL_DELAY = 1  # seconds
LOGIN_MAX_DELAY = 30  # seconds

# Back-off. After an update with no data the coordinator doubles its interval
# up to UPDATE_BACKOFF_MAX; after an HTTP 403/429 every request is paused,
# starting at BLOCK_INITIAL_DELAY and doubling up to BLOCK_MAX_DELAY.
UPDATE_BACKOFF_MAX = 30 * 60  # seconds
BLOCK_INITIAL_DELAY = 5 * 60  # seconds
BLOCK_MAX_DELAY = 60 * 60  # seconds

# Debug options
DEBUG_ENABLED = False
LOG_API_RESPONSES = False  # Set to True to log full API responses
LOG_TOKEN_RESPONSES = (
    False  # Set to True to log token-related responses (login, refresh)
)
