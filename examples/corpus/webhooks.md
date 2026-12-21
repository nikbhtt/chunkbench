# Webhooks

Webhooks send an HTTPS POST to your endpoint when something happens in a workspace, such as an invoice being paid or a customer being created.

## Verifying signatures

Each delivery has a Ledgerly-Signature header. It is an HMAC-SHA256 of the timestamp and the raw request body, made with your endpoint's signing secret. Reject deliveries whose timestamp is more than 5 minutes old to stop replayed requests.

## Retries

Your endpoint must answer with a 2xx status within 10 seconds. Any other result counts as a failure. Failed deliveries are retried with exponential backoff for up to 3 days. After 3 days of failures the endpoint is disabled and workspace admins get an email.

## Ordering

Deliveries are not guaranteed to arrive in order. Use the created timestamp in the event body, not the arrival time, when you apply changes.

## Event types

You can subscribe to all events or choose specific types. Subscribing to fewer types lowers the load on your endpoint. The event list in the dashboard shows the payload of the last 30 days of deliveries for each endpoint.
