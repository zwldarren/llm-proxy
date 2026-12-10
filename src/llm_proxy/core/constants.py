# Default retry and fallback settings
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_FALLBACK_ATTEMPTS = 10
# Chunk interval at which the streaming loop polls for client disconnects
# (chunk 1 is always checked; see stream_lifecycle.check_client_disconnect).
DEFAULT_DISCONNECT_CHECK_INTERVAL = 10

# Token encoding cache size (LRU cache max entries)
TOKEN_ENCODING_CACHE_SIZE = 10000

API_KEY_CACHE_TTL_SECONDS = 60

LOCKOUT_CLEANUP_INTERVAL_SECONDS = 60
