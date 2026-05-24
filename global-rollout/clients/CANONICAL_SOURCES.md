# Client Source Deduplication Notice

The native NRSIP bootstrap clients exist in two locations:

## SDK/Standalone Clients (this directory)
- `ios/NRSIPBootstrapClient.swift` — lightweight SDK client for embedding
- `android/NrsipBootstrapService.kt` — lightweight SDK client for embedding
- `bootstrap.py` — Python reference client

## Full App Clients
- `../apps/apple/NRSClient/Sources/NRSIPBootstrapClient.swift` — full iOS app version
- `../apps/android/app/src/main/java/ai/velariq/prism/nrs/NrsipBootstrapService.kt` — full Android app version

## Keeping in Sync

The app clients (`apps/`) are the canonical, most-complete implementations.
When making protocol changes (endpoint paths, handshake flow, signing):

1. Update `apps/` first (canonical)
2. Port changes to `clients/` (SDK)
3. Ensure both use identical endpoint paths and signing logic
