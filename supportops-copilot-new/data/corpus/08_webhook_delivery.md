# Webhook Delivery
Webhook retries occur with exponential backoff for up to 24 hours.
Delivery failures are often caused by endpoint timeouts or invalid signatures.
Support should verify the signing secret and inspect recent retry logs.

