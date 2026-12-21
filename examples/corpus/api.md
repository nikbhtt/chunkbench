# API

The Ledgerly REST API uses JSON over HTTPS. Every request must send an API key in the Authorization header as a bearer token.

## API keys

API keys are created per workspace under Settings, Developers. A key is shown once when it is created, so store it in a secrets manager. Keys can be scoped to read-only access. Keys that have not been used for 90 days are disabled automatically.

## Rate limits

Each API key may make 600 requests per minute. Bulk endpoints count as 10 requests each. When you go over the limit the API answers with status 429 and a Retry-After header that says how many seconds to wait.

## Pagination

List endpoints return at most 100 items per page. Use the cursor from the next field to fetch the following page; page numbers are not supported. A cursor expires after 24 hours.

## Idempotency

POST requests accept an Idempotency-Key header. If the same key is sent again within 24 hours, the API returns the first response instead of creating a duplicate invoice or payment.

## Versioning

The API version is set by date in the Ledgerly-Version header. Breaking changes only ship in a new version, and each version is supported for at least 18 months after its successor is released.
