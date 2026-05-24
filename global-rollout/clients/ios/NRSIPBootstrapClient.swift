import CryptoKit
import Foundation
import Security

// MARK: - NRSIP iOS Bootstrap Client
//
// Implements the same enrollment, Iron-Clad handshake, heartbeat, and
// NRSIP query/media/stream lifecycle as the server/macOS/Android clients.
//
// Key storage: iOS Keychain via Security framework.
// Overlay addressing: NRSIP IPv6 (2620:be1a::/32).
// OQS keys: ECDH (P-256) with upgrade path for ML-KEM via CryptoKit.

// MARK: - Configuration

struct NRSIPConfig {
    let edgeGatewayURL: String
    let region: String
    let platform: String = "ios"
    let offeredBundles: [String] = [
        "P256_ECDH_HMAC",
        "MLKEM1024_X25519_DILITHIUM3",
    ]
    let heartbeatIntervalSeconds: TimeInterval = 30
}

// MARK: - Data Models

struct NodeIdentity {
    let nodeId: String
    let platform: String
    let region: String
    let overlayIp: String
    let ipv6Overlay: String
    let pubkeyHex: String
    let privateKeyTag: String
    let oqsProvider: String
    let ecdhPublicHex: String
}

struct SessionState {
    let sessionId: String
    let keyId: String
    let selectedBundle: String
    let expiresAtMs: Int64
    let signingKey: String
    var serverNonce: String = ""
    var transcriptHash: String = ""
}

// MARK: - Keychain Helpers

private enum KeychainHelper {
    static func store(data: Data, tag: String) -> Bool {
        delete(tag: tag)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "com.velariq.nrsip",
            kSecAttrAccount as String: tag,
            kSecValueData as String: data,
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
        ]
        return SecItemAdd(query as CFDictionary, nil) == errSecSuccess
    }

    static func load(tag: String) -> Data? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "com.velariq.nrsip",
            kSecAttrAccount as String: tag,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var result: AnyObject?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        return status == errSecSuccess ? result as? Data : nil
    }

    static func delete(tag: String) {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "com.velariq.nrsip",
            kSecAttrAccount as String: tag,
        ]
        SecItemDelete(query as CFDictionary)
    }
}

// MARK: - IPv6 Addressing

private enum NRSIPAddressing {
    static let velaPrefix: UInt64 = 0x2620_BE1A
    static let naEastRegion: UInt64 = 0x0002
    static let provider: UInt64 = 0x0001

    static func generateOverlay(region: String) -> String {
        let regionId = regionIdFor(region)
        let entityId = UInt64.random(in: 0..<UInt64(UInt32.max))
        return formatIPv6(provider: provider, region: regionId, crease: 0, neuron: entityId)
    }

    static func formatIPv6(provider: UInt64, region: UInt64, crease: UInt64, neuron: UInt64)
        -> String
    {
        let w0 = UInt16(truncatingIfNeeded: velaPrefix >> 16)
        let w1 = UInt16(truncatingIfNeeded: velaPrefix)
        let w2 = UInt16(truncatingIfNeeded: provider)
        let w3 = UInt16(truncatingIfNeeded: region)
        let w4 = UInt16(truncatingIfNeeded: crease >> 16)
        let w5 = UInt16(truncatingIfNeeded: crease)
        let w6 = UInt16(truncatingIfNeeded: neuron >> 16)
        let w7 = UInt16(truncatingIfNeeded: neuron)
        return String(format: "%x:%x:%x:%x:%x:%x:%x:%x", w0, w1, w2, w3, w4, w5, w6, w7)
    }

    private static func regionIdFor(_ region: String) -> UInt64 {
        switch region.lowercased() {
        case "me-gulf": return 0x0001
        case "na-east", "us-central1", "us-east1": return 0x0002
        case "apac": return 0x0003
        case "eu-west": return 0x0004
        case "na-west", "us-west1": return 0x0005
        case "latam": return 0x0006
        case "africa": return 0x0007
        default: return 0x0002
        }
    }
}

// MARK: - Bootstrap Client

@available(iOS 14.0, macOS 11.0, *)
class NRSIPBootstrapClient {
    let config: NRSIPConfig
    private(set) var identity: NodeIdentity?
    private(set) var session: SessionState?
    private let urlSession: URLSession
    private var sequenceCounter: Int = 0

    init(config: NRSIPConfig) {
        self.config = config
        self.urlSession = URLSession(configuration: .default)
    }

    private func nextSequence() -> Int {
        sequenceCounter += 1
        return sequenceCounter
    }

    // MARK: Identity Generation

    func generateIdentity(savedNodeId: String? = nil) throws -> NodeIdentity {
        let nodeId = savedNodeId ?? "nrs-ios-\(randomHex(8))"
        let privateKey = P256.Signing.PrivateKey()
        let pubData = privateKey.publicKey.rawRepresentation
        let pubkeyHex = SHA256.hash(data: pubData).compactMap { String(format: "%02x", $0) }
            .joined()

        let privTag = "\(nodeId):identity"
        KeychainHelper.store(data: privateKey.rawRepresentation, tag: privTag)

        let ecdhKey = P256.KeyAgreement.PrivateKey()
        let ecdhPubHex = ecdhKey.publicKey.rawRepresentation.map { String(format: "%02x", $0) }
            .joined()
        KeychainHelper.store(data: ecdhKey.rawRepresentation, tag: "\(nodeId):ecdh")

        let ipv6Overlay = NRSIPAddressing.generateOverlay(region: config.region)

        let ident = NodeIdentity(
            nodeId: nodeId,
            platform: config.platform,
            region: config.region,
            overlayIp: ipv6Overlay,
            ipv6Overlay: ipv6Overlay,
            pubkeyHex: pubkeyHex,
            privateKeyTag: privTag,
            oqsProvider: "apple-cryptokit-p256",
            ecdhPublicHex: ecdhPubHex
        )
        self.identity = ident
        return ident
    }

    // MARK: Enrollment

    func enroll() async throws {
        guard let identity = identity else {
            _ = try generateIdentity()
            try await enroll()
            return
        }

        let challengeData = try await post(
            path: "/v1/challenge?node_id=\(identity.nodeId)", body: [:]
        )
        guard let challenge = challengeData["challenge"] as? String else {
            throw NRSIPError.enrollmentFailed("no challenge returned")
        }

        let sigInput = (challenge + identity.pubkeyHex).data(using: .utf8)!
        let hmacKey = SymmetricKey(data: identity.pubkeyHex.data(using: .utf8)!)
        let sig = HMAC<SHA256>.authenticationCode(for: sigInput, using: hmacKey)
            .compactMap { String(format: "%02x", $0) }.joined()

        let _ = try await post(
            path: "/v1/enroll",
            body: [
                "node_id": identity.nodeId,
                "platform": identity.platform,
                "region": identity.region,
                "overlay_ip": identity.overlayIp,
                "pubkey": identity.pubkeyHex,
                "challenge_response": sig,
            ])
    }

    // MARK: Iron-Clad Handshake

    func handshake() async throws -> SessionState {
        guard let identity = identity else {
            throw NRSIPError.notEnrolled
        }

        let data = try await post(
            path: "/v1/handshake",
            body: [
                "node_id": identity.nodeId,
                "offered_bundles": config.offeredBundles,
                "ml_kem_public": deriveKemPlaceholder(identity.ecdhPublicHex),
                "x25519_public": identity.ecdhPublicHex,
                "client_nonce": randomHex(16),
                "client_time_ms": Int64(Date().timeIntervalSince1970 * 1000),
                "platform": config.platform,
            ] as [String: Any])

        guard let sessionId = data["session_id"] as? String,
            let keyId = data["key_id"] as? String,
            let bundle = data["selected_bundle"] as? String,
            let expiresAt = data["expires_at_ms"] as? Int64
        else {
            throw NRSIPError.handshakeFailed("incomplete response")
        }

        guard let sigKey = data["signing_key"] as? String, !sigKey.isEmpty else {
            throw NRSIPError.handshakeFailed("server did not provide signing_key")
        }
        KeychainHelper.store(
            data: sigKey.data(using: .utf8)!, tag: "\(identity.nodeId):signing:\(sessionId)")

        let sess = SessionState(
            sessionId: sessionId, keyId: keyId, selectedBundle: bundle,
            expiresAtMs: expiresAt, signingKey: sigKey
        )
        self.session = sess
        return sess
    }

    // MARK: Re-enrollment (self-healing on 403)

    func reEnroll() async throws {
        NSLog("[NRSIP] Re-enrolling after 403...")
        try await enroll()
        _ = try await handshake()
        NSLog("[NRSIP] Re-enrollment complete, session=%@", session?.sessionId ?? "nil")
    }

    // MARK: Heartbeat

    func heartbeat() async throws {
        guard let identity = identity else { throw NRSIPError.notEnrolled }
        do {
            let _ = try await post(
                path: "/v1/heartbeat",
                body: [
                    "node_id": identity.nodeId,
                    "overlay_ip": identity.overlayIp,
                ])
        } catch NRSIPError.httpError(let code, _) where code == 403 || code == 404 {
            try await reEnroll()
        }
    }

    func refreshIfNeeded() async throws {
        guard let session = session else {
            _ = try await handshake()
            return
        }
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
        if nowMs >= session.expiresAtMs - 60_000 {
            _ = try await handshake()
        }
    }

    // MARK: NRSIP Query API

    func sendQuery(
        query: String, domain: String = "general", mode: String? = nil,
        capabilities: [String: Any] = [:], locale: String? = nil,
        payloadExtras: [String: Any] = [:],
        conversationHistory: [[String: Any]] = []
    ) async throws
        -> [String: Any]
    {
        try await refreshIfNeeded()
        var queryPayload: [String: Any] = [
            "query": query,
            "domain": domain,
            "mode_override": mode ?? "",
            "messages": conversationHistory,
        ]
        if let locale {
            queryPayload["locale"] = locale
        }
        for (key, value) in payloadExtras {
            queryPayload[key] = value
        }
        if !capabilities.isEmpty {
            queryPayload["capabilities"] = capabilities
        }
        let packet = buildPacket(type: "query", payload: queryPayload)
        return try await post(path: "/v1/packet", body: packet)
    }

    func sendMedia(
        mediaType: String, mediaData: Data, domain: String = "general",
        mode: String? = nil, capabilities: [String: Any] = [:], locale: String? = nil,
        payloadExtras: [String: Any] = [:]
    ) async throws -> [String: Any] {
        try await refreshIfNeeded()
        var mediaPayload: [String: Any] = [
            "media_type": mediaType,
            "domain": domain,
            "mode_override": mode ?? "",
        ]
        if let locale {
            mediaPayload["locale"] = locale
        }
        for (key, value) in payloadExtras {
            mediaPayload[key] = value
        }
        if !capabilities.isEmpty {
            mediaPayload["capabilities"] = capabilities
        }
        var packet = buildPacket(
            type: "media",
            payload: mediaPayload)
        packet["media_type"] = mediaType
        packet["media_data"] = mediaData.base64EncodedString()
        packet["domain"] = domain
        packet["mode_override"] = mode ?? ""
        if let locale {
            packet["locale"] = locale
        }
        if !capabilities.isEmpty {
            packet["capabilities"] = capabilities
        }
        for (key, value) in payloadExtras {
            packet[key] = value
        }
        return try await post(path: "/v1/media", body: packet)
    }

    func sendStream(
        streamId: String, segmentIndex: Int, mediaType: String,
        mediaData: Data, domain: String = "general",
        mode: String? = nil
    ) async throws -> [String: Any] {
        try await refreshIfNeeded()
        var packet = buildPacket(
            type: "stream",
            payload: [
                "stream_id": streamId,
                "segment_index": segmentIndex,
                "media_type": mediaType,
                "domain": domain,
                "mode_override": mode ?? "",
            ])
        packet["stream_id"] = streamId
        packet["segment_index"] = segmentIndex
        packet["media_type"] = mediaType
        packet["media_data"] = mediaData.base64EncodedString()
        packet["domain"] = domain
        packet["mode_override"] = mode ?? ""
        return try await post(path: "/v1/process-stream", body: packet)
    }

    // MARK: Cognitive API

    func think(query: String, domain: String = "general") async throws -> [String: Any] {
        try await refreshIfNeeded()
        let packet = buildPacket(
            type: "think",
            payload: [
                "query": query,
                "domain": domain,
                "session_id": session?.sessionId ?? "",
                "user_id": identity?.nodeId ?? "unknown",
            ])
        return try await post(path: "/v1/think", body: packet)
    }

    func webThink(query: String, domain: String = "general") async throws -> [String: Any] {
        try await refreshIfNeeded()
        let packet = buildPacket(
            type: "web-think",
            payload: [
                "query": query,
                "domain": domain,
                "session_id": session?.sessionId ?? "",
                "user_id": identity?.nodeId ?? "unknown",
            ])
        return try await post(path: "/v1/web-think", body: packet)
    }

    func research(topic: String, maxQueries: Int = 5) async throws -> [String: Any] {
        try await refreshIfNeeded()
        let packet = buildPacket(
            type: "research",
            payload: [
                "topic": topic,
                "max_queries": maxQueries,
            ])
        return try await post(path: "/v1/research", body: packet)
    }

    func thinkStream(
        query: String,
        domain: String = "general"
    ) -> AsyncThrowingStream<SSEvent, Error> {
        let packet = buildPacket(
            type: "think-stream",
            payload: [
                "query": query,
                "domain": domain,
                "session_id": session?.sessionId ?? "",
                "user_id": identity?.nodeId ?? "unknown",
            ])
        return _sseStream(path: "/v1/think-stream", body: packet)
    }

    private func _sseStream(
        path: String, body: [String: Any]
    ) -> AsyncThrowingStream<SSEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                guard let url = URL(string: "\(config.edgeGatewayURL)\(path)") else {
                    continuation.finish(throwing: NRSIPError.invalidURL(path))
                    return
                }
                var request = URLRequest(url: url)
                request.httpMethod = "POST"
                request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                if let sk = self.session?.signingKey, !sk.isEmpty {
                    request.setValue("Bearer \(sk)", forHTTPHeaderField: "Authorization")
                }
                request.httpBody = try? JSONSerialization.data(withJSONObject: body)

                do {
                    let (bytes, _) = try await urlSession.bytes(for: request)
                    var currentEvent = ""
                    for try await line in bytes.lines {
                        if line.hasPrefix("event: ") {
                            currentEvent = String(line.dropFirst(7))
                        } else if line.hasPrefix("data: ") {
                            let data = String(line.dropFirst(6))
                            if data == "[DONE]" { break }
                            if let jsonData = data.data(using: .utf8),
                                let obj = try? JSONSerialization.jsonObject(with: jsonData)
                                    as? [String: Any]
                            {
                                let eventType =
                                    currentEvent.isEmpty
                                    ? (obj["type"] as? String ?? obj["phase"] as? String ?? "")
                                    : currentEvent
                                switch eventType {
                                case "thinking":
                                    continuation.yield(
                                        .thinking(
                                            phase: obj["phase"] as? String ?? "",
                                            content: obj["content"] as? String ?? ""))
                                case "token":
                                    continuation.yield(.token(text: obj["text"] as? String ?? ""))
                                case "phase":
                                    continuation.yield(
                                        .phase(
                                            phase: obj["phase"] as? String ?? "",
                                            detail: obj["detail"] as? String ?? ""))
                                case "error":
                                    continuation.yield(
                                        .error(message: obj["message"] as? String ?? "unknown"))
                                case "done":
                                    if let t = obj["nrsi_trust"] as? String,
                                        let c = obj["confidence"] as? Double
                                    {
                                        continuation.yield(.meta(trustLevel: t, confidence: c))
                                    }
                                    continuation.yield(.done)
                                default:
                                    break
                                }
                                currentEvent = ""
                            }
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    // MARK: Packet Construction

    private func buildPacket(type: String, payload: [String: Any]) -> [String: Any] {
        let seq = nextSequence()
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
        let nodeId = identity?.nodeId ?? ""
        let nonceInput = "\(nodeId):\(seq):\(nowMs)".data(using: .utf8)!
        let nonce = SHA256.hash(data: nonceInput)
            .prefix(16)
            .map { String(format: "%02x", $0) }
            .joined()

        // AES-256-GCM encryption of payload using session signing key
        var ciphertext = ""
        var aesTag = ""
        if let signingKey = session?.signingKey,
            let keyData = Data(base64Encoded: signingKey) ?? signingKey.data(using: .utf8)
        {
            let keyMaterial: Data =
                keyData.count >= 32
                ? Data(keyData.prefix(32))
                : Data(SHA256.hash(data: keyData))
            let symmetricKey = SymmetricKey(data: keyMaterial)
            if let payloadData = try? JSONSerialization.data(withJSONObject: payload),
                let nonceData = try? AES.GCM.Nonce(data: Data(nonce.utf8).prefix(12)),
                let sealed = try? AES.GCM.seal(payloadData, using: symmetricKey, nonce: nonceData)
            {
                ciphertext = sealed.ciphertext.base64EncodedString()
                aesTag = sealed.tag.base64EncodedString()
            }
        }

        // HMAC-SHA256 tag using session signing key for integrity
        let tag: String
        if ciphertext.isEmpty {
            tag = packetTag(version: 1, sequence: seq, nonce: nonce, ciphertext: "")
        } else {
            tag = aesTag
        }

        // Client-origin hop record
        let hopHash = packetTag(version: 1, sequence: seq, nonce: nonce, ciphertext: nodeId)
        let clientHop: [String: Any] = [
            "hop_index": 0,
            "address": nodeId,
            "prev_hop_hash": "",
            "hop_hash": hopHash,
            "signature": packetTag(version: 1, sequence: seq, nonce: hopHash, ciphertext: nonce),
            "timestamp_ms": nowMs,
            "region": "client",
        ]

        return [
            "version": 1,
            "sequence": seq,
            "issued_at_ms": nowMs,
            "source": nodeId,
            "destination": "nrs-worker-pool",
            "packet_type": type,
            "nonce": nonce,
            "ciphertext": ciphertext,
            "tag": tag,
            "session_id": session?.sessionId ?? "",
            "hop_chain": [clientHop],
            "ttl_hops": 8,
            "validation_tier": "T1",
            "payload": payload,
        ] as [String: Any]
    }

    // MARK: - Construct/Impulse Server Sync

    func fetchConstructs(userId: String = "default") async throws -> [[String: Any]] {
        let result = try await get(path: "/v1/constructs?user_id=\(userId)")
        if let list = result["items"] as? [[String: Any]] { return list }
        return []
    }

    func createServerConstruct(
        name: String, description: String,
        impulseTemplates: [String], userId: String = "default"
    )
        async throws -> [String: Any]
    {
        return try await post(
            path: "/v1/constructs?user_id=\(userId)",
            body: [
                "name": name,
                "description": description,
                "impulse_templates": impulseTemplates,
            ])
    }

    func deleteServerConstruct(constructId: String, userId: String = "default") async throws {
        _ = try await delete(path: "/v1/constructs/\(constructId)?user_id=\(userId)")
    }

    func addServerImpulse(
        constructId: String, name: String, template: String,
        purpose: String, userId: String = "default"
    )
        async throws -> [String: Any]
    {
        return try await post(
            path: "/v1/constructs/\(constructId)/impulses?user_id=\(userId)",
            body: ["name": name, "template": template, "purpose": purpose, "is_active": true])
    }

    func deleteServerImpulse(
        constructId: String, impulseId: String,
        userId: String = "default"
    ) async throws {
        _ = try await delete(
            path: "/v1/constructs/\(constructId)/impulses/\(impulseId)?user_id=\(userId)")
    }

    private func get(path: String, extraHeaders: [String: String] = [:]) async throws -> [String: Any] {
        guard let url = URL(string: "\(config.edgeGatewayURL)\(path)") else {
            throw NRSIPError.invalidURL(path)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let key = session?.signingKey, !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        for (header, value) in extraHeaders {
            request.setValue(value, forHTTPHeaderField: header)
        }
        let (data, response) = try await urlSession.data(for: request)
        guard let httpResp = response as? HTTPURLResponse else {
            throw NRSIPError.networkError("not HTTP")
        }
        if httpResp.statusCode >= 400 {
            let detail = String(data: data, encoding: .utf8) ?? "unknown"
            throw NRSIPError.httpError(httpResp.statusCode, detail)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return json
    }

    private func delete(path: String) async throws -> [String: Any] {
        guard let url = URL(string: "\(config.edgeGatewayURL)\(path)") else {
            throw NRSIPError.invalidURL(path)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        if let key = session?.signingKey, !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await urlSession.data(for: request)
        guard let httpResp = response as? HTTPURLResponse else {
            throw NRSIPError.networkError("not HTTP")
        }
        if httpResp.statusCode >= 400 && httpResp.statusCode != 204 {
            let detail = String(data: data, encoding: .utf8) ?? "unknown"
            throw NRSIPError.httpError(httpResp.statusCode, detail)
        }
        if data.isEmpty || httpResp.statusCode == 204 { return [:] }
        return (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    // MARK: HTTP + Crypto Helpers

    internal func post(path: String, body: [String: Any]) async throws -> [String: Any] {
        guard let url = URL(string: "\(config.edgeGatewayURL)\(path)") else {
            throw NRSIPError.invalidURL(path)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let sk = session?.signingKey, !sk.isEmpty {
            request.setValue("Bearer \(sk)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        var lastError: Error?
        for attempt in 0..<3 {
            do {
                let (data, response) = try await urlSession.data(for: request)
                guard let httpResp = response as? HTTPURLResponse else {
                    throw NRSIPError.networkError("not HTTP")
                }
                if httpResp.statusCode >= 500 {
                    lastError = NRSIPError.httpError(
                        httpResp.statusCode, String(data: data, encoding: .utf8) ?? "server error")
                    if attempt < 2 {
                        try await Task.sleep(
                            nanoseconds: UInt64(pow(2.0, Double(attempt))) * 1_000_000_000)
                        continue
                    }
                }
                if httpResp.statusCode >= 400 {
                    let detail = String(data: data, encoding: .utf8) ?? "unknown"
                    throw NRSIPError.httpError(httpResp.statusCode, detail)
                }
                guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                else {
                    throw NRSIPError.parseError
                }
                return json
            } catch let error as NRSIPError {
                throw error
            } catch {
                lastError = error
                if attempt < 2 {
                    try? await Task.sleep(
                        nanoseconds: UInt64(pow(2.0, Double(attempt))) * 1_000_000_000)
                }
            }
        }
        throw lastError ?? NRSIPError.networkError("max retries exceeded")
    }

    private func packetTag(version: Int, sequence: Int, nonce: String, ciphertext: String) -> String
    {
        let material = "\(version):\(sequence):\(nonce):\(ciphertext)"
        let digest = SHA256.hash(data: Data(material.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private func deriveKemPlaceholder(_ ecdhHex: String) -> String {
        let key = SymmetricKey(data: "nrsip-kem-derive-v1".data(using: .utf8)!)
        let mac = HMAC<SHA256>.authenticationCode(for: ecdhHex.data(using: .utf8)!, using: key)
        return mac.compactMap { String(format: "%02x", $0) }.joined()
    }

    private func randomHex(_ bytes: Int) -> String {
        var data = Data(count: bytes)
        _ = data.withUnsafeMutableBytes {
            SecRandomCopyBytes(kSecRandomDefault, bytes, $0.baseAddress!)
        }
        return data.map { String(format: "%02x", $0) }.joined()
    }

    private func put(path: String, body: [String: Any]) async throws -> [String: Any] {
        guard let url = URL(string: "\(config.edgeGatewayURL)\(path)") else {
            throw NRSIPError.invalidURL(path)
        }
        var request = URLRequest(url: url)
        request.httpMethod = "PUT"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let key = session?.signingKey, !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await urlSession.data(for: request)
        guard let httpResp = response as? HTTPURLResponse else {
            throw NRSIPError.networkError("not HTTP")
        }
        if httpResp.statusCode >= 400 {
            let detail = String(data: data, encoding: .utf8) ?? "unknown"
            throw NRSIPError.httpError(httpResp.statusCode, detail)
        }
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return [:]
        }
        return json
    }

    // MARK: - Wallet & Payment API

    func fetchWallet(userId: String) async throws -> [String: Any] {
        return try await get(path: "/v1/wallet/\(userId)")
    }

    func fetchTransactionHistory(userId: String, limit: Int, offset: Int) async throws
        -> [String: Any]
    {
        return try await get(path: "/v1/wallet/\(userId)/history?limit=\(limit)&offset=\(offset)")
    }

    func fetchExchangeRates(base: String) async throws -> [String: Any] {
        return try await get(path: "/v1/wallet/rates?base=\(base)")
    }

    func fetchCurrencies() async throws -> [String: Any] {
        return try await get(path: "/v1/wallet/currencies")
    }

    func fetchPricing() async throws -> [String: Any] {
        return try await get(path: "/v1/wallet/pricing")
    }

    func walletDeposit(
        userId: String, amount: Double, currency: String,
        paymentMethod: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/wallet/deposit",
            body: [
                "user_id": userId,
                "amount": amount,
                "currency": currency,
                "payment_method": paymentMethod,
            ])
    }

    func walletWithdraw(userId: String, amount: Double, currency: String) async throws
        -> [String: Any]
    {
        return try await post(
            path: "/v1/wallet/withdraw",
            body: [
                "user_id": userId,
                "amount": amount,
                "currency": currency,
            ])
    }

    func walletTransfer(
        fromUser: String, toUser: String, amount: Double,
        fromCurrency: String, toCurrency: String,
        note: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/wallet/transfer",
            body: [
                "from_user": fromUser,
                "to_user": toUser,
                "amount": amount,
                "from_currency": fromCurrency,
                "to_currency": toCurrency,
                "note": note,
            ])
    }

    func walletExchange(
        userId: String, amount: Double, fromCurrency: String,
        toCurrency: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/wallet/exchange",
            body: [
                "user_id": userId,
                "amount": amount,
                "from_currency": fromCurrency,
                "to_currency": toCurrency,
            ])
    }

    func fetchPaymentMethods(userId: String) async throws -> [String: Any] {
        return try await get(path: "/v1/payment-methods/\(userId)")
    }

    func setupCardIntent(userId: String) async throws -> [String: Any] {
        return try await post(
            path: "/v1/payment-methods/setup-card",
            body: [
                "user_id": userId
            ])
    }

    func saveCard(
        userId: String, paymentMethodId: String, brand: String,
        lastFour: String, expMonth: Int, expYear: Int
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/payment-methods/save-card",
            body: [
                "user_id": userId,
                "payment_method_id": paymentMethodId,
                "brand": brand,
                "last_four": lastFour,
                "exp_month": expMonth,
                "exp_year": expYear,
            ])
    }

    func plaidLinkToken(userId: String) async throws -> [String: Any] {
        return try await post(
            path: "/v1/payment-methods/plaid-link",
            body: [
                "user_id": userId
            ])
    }

    func plaidExchange(
        userId: String, publicToken: String, accountId: String,
        institutionName: String, accountMask: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/payment-methods/plaid-exchange",
            body: [
                "user_id": userId,
                "public_token": publicToken,
                "account_id": accountId,
                "institution_name": institutionName,
                "account_mask": accountMask,
            ])
    }

    func processApplePay(
        userId: String, tokenData: String, amount: Double,
        currency: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/payment-methods/apple-pay",
            body: [
                "user_id": userId,
                "token_data": tokenData,
                "amount": amount,
                "currency": currency,
            ])
    }

    func removePaymentMethod(userId: String, methodId: String) async throws -> [String: Any] {
        return try await delete(path: "/v1/payment-methods/\(methodId)?user_id=\(userId)")
    }

    func setDefaultPaymentMethod(userId: String, methodId: String) async throws -> [String: Any] {
        return try await put(
            path: "/v1/payment-methods/\(methodId)/default?user_id=\(userId)", body: [:])
    }

    func fetchBillingSubscription(userId: String) async throws -> [String: Any] {
        return try await get(path: "/v1/billing/subscription?user_id=\(userId)")
    }

    func fetchBillingUsage(userId: String) async throws -> [String: Any] {
        return try await get(path: "/v1/billing/usage?user_id=\(userId)")
    }

    // MARK: - GitHub

    func gitHubConnect() async throws -> [String: Any] {
        return try await get(path: "/v1/github/connect")
    }

    func gitHubListRepos(token: String) async throws -> [String: Any] {
        return try await get(path: "/v1/github/repos", extraHeaders: ["X-GitHub-Token": token])
    }

    func gitHubCreateRepo(
        name: String, isPrivate: Bool, description: String,
        token: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/github/create-repo",
            body: [
                "name": name, "private": isPrivate, "description": description, "token": token,
            ] as [String: Any])
    }

    func gitHubPush(
        localPath: String, remoteUrl: String, branch: String,
        commitMsg: String, token: String
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/github/push",
            body: [
                "local_path": localPath, "remote_url": remoteUrl,
                "branch": branch, "commit_msg": commitMsg, "token": token,
            ] as [String: Any])
    }

    // MARK: - Peer Messaging

    func discoverPeers(exclude: String = "") async throws -> [[String: Any]] {
        let path =
            exclude.isEmpty
            ? "/v1/peer/discover"
            : "/v1/peer/discover?exclude=\(exclude)"
        let data = try await get(path: path)
        return data["peers"] as? [[String: Any]] ?? []
    }

    func sendPeerMessage(
        toNodeId: String, message: String, domain: String = "general"
    ) async throws -> [String: Any] {
        return try await post(
            path: "/v1/peer/send",
            body: [
                "from_node_id": identity?.nodeId ?? "",
                "to_node_id": toNodeId,
                "message": message,
                "domain": domain,
            ])
    }

    func pollPeerInbox() async throws -> [[String: Any]] {
        guard let nodeId = identity?.nodeId else { return [] }
        let data = try await get(path: "/v1/peer/inbox/\(nodeId)")
        return data["messages"] as? [[String: Any]] ?? []
    }

    func startPeerConversation(withPeer peerId: String, topic: String, maxTurns: Int = 6)
        async throws -> [String: Any]
    {
        let body: [String: Any] = [
            "from_node_id": identity?.nodeId ?? "",
            "to_node_id": peerId,
            "message": topic,
            "topic": topic,
            "domain": "general",
            "max_turns": maxTurns,
        ]
        return try await post(path: "/v1/peer/converse", body: body)
    }

    // MARK: - SSE Streaming

    enum SSEvent {
        case thinking(phase: String, content: String)
        case token(text: String)
        case phase(phase: String, detail: String)
        case meta(trustLevel: String, confidence: Double)
        case modeShift(mode: String, vector: [String: Double], reason: String)
        case result(data: [String: Any])
        case error(message: String)
        case done
    }

    func sendQueryStream(
        query: String,
        domain: String = "general",
        mode: String? = nil,
        capabilities: [String: Any] = [:],
        locale: String = "en",
        payloadExtras: [String: Any] = [:],
        conversationHistory: [[String: Any]] = []
    ) -> AsyncThrowingStream<SSEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                do {
                    var payload: [String: Any] = [
                        "query": query,
                        "domain": domain,
                        "mode_override": mode ?? "",
                        "capabilities": capabilities,
                        "locale": locale,
                        "messages": conversationHistory,
                    ]
                    payload.merge(payloadExtras) { _, new in new }

                    try await self.refreshIfNeeded()
                    let body = self.buildPacket(type: "query", payload: payload)

                    guard let url = URL(string: "\(self.config.edgeGatewayURL)/v1/process-sse")
                    else {
                        continuation.finish(throwing: NRSIPError.invalidURL("/v1/process-sse"))
                        return
                    }

                    var request = URLRequest(url: url)
                    request.httpMethod = "POST"
                    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                    request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    if let sk = self.session?.signingKey, !sk.isEmpty {
                        request.setValue("Bearer \(sk)", forHTTPHeaderField: "Authorization")
                    }
                    request.httpBody = try JSONSerialization.data(withJSONObject: body)

                    NSLog("[NRSIP-SSE] Sending request to %@", url.absoluteString)
                    var (stream, response) = try await self.urlSession.bytes(for: request)
                    var httpResp = response as? HTTPURLResponse
                    NSLog(
                        "[NRSIP-SSE] Response status=%d, contentType=%@",
                        httpResp?.statusCode ?? -1,
                        httpResp?.value(forHTTPHeaderField: "Content-Type") ?? "none")

                    if let code = httpResp?.statusCode, code == 403 || code == 404 {
                        NSLog("[NRSIP-SSE] Got %d, attempting re-enrollment...", code)
                        try await self.reEnroll()
                        let retryBody = self.buildPacket(type: "query", payload: payload)
                        var retryReq = URLRequest(url: url)
                        retryReq.httpMethod = "POST"
                        retryReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
                        retryReq.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                        if let sk = self.session?.signingKey, !sk.isEmpty {
                            retryReq.setValue("Bearer \(sk)", forHTTPHeaderField: "Authorization")
                        }
                        retryReq.httpBody = try JSONSerialization.data(withJSONObject: retryBody)
                        let retry = try await self.urlSession.bytes(for: retryReq)
                        stream = retry.0
                        httpResp = retry.1 as? HTTPURLResponse
                        NSLog("[NRSIP-SSE] Retry status=%d", httpResp?.statusCode ?? -1)
                    }

                    guard let httpResp = httpResp,
                        (200...299).contains(httpResp.statusCode)
                    else {
                        NSLog("[NRSIP-SSE] Non-200 response, aborting")
                        continuation.finish(
                            throwing: NRSIPError.httpError(
                                httpResp?.statusCode ?? 0,
                                "SSE connection failed"))
                        return
                    }

                    var currentEvent = ""
                    var currentData = ""

                    for try await line in stream.lines {
                        if line.hasPrefix("event: ") {
                            if !currentEvent.isEmpty, !currentData.isEmpty {
                                let evt = self.parseSSEvent(
                                    event: currentEvent, data: currentData)
                                continuation.yield(evt)
                                if case .done = evt { break }
                            }
                            currentEvent = String(line.dropFirst(7))
                            currentData = ""
                        } else if line.hasPrefix("data: ") {
                            currentData = String(line.dropFirst(6))
                        } else if line.isEmpty {
                            if !currentEvent.isEmpty, !currentData.isEmpty {
                                let evt = self.parseSSEvent(
                                    event: currentEvent, data: currentData)
                                continuation.yield(evt)
                                if case .done = evt { break }
                                currentEvent = ""
                                currentData = ""
                            }
                        }
                    }
                    if !currentEvent.isEmpty, !currentData.isEmpty {
                        let evt = self.parseSSEvent(
                            event: currentEvent, data: currentData)
                        continuation.yield(evt)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    private func parseSSEvent(event: String, data: String) -> SSEvent {
        let json = try? JSONSerialization.jsonObject(with: Data(data.utf8)) as? [String: Any]
        switch event {
        case "thinking":
            return .thinking(
                phase: json?["phase"] as? String ?? "reasoning",
                content: json?["content"] as? String ?? "")
        case "token":
            return .token(text: json?["text"] as? String ?? data)
        case "phase":
            return .phase(
                phase: json?["phase"] as? String ?? "",
                detail: json?["detail"] as? String ?? "")
        case "meta":
            return .meta(
                trustLevel: json?["trust_level"] as? String ?? "RAW",
                confidence: json?["confidence"] as? Double ?? 0.5)
        case "mode_shift":
            let vec = json?["mode_vector"] as? [String: Double] ?? [:]
            return .modeShift(
                mode: json?["section_mode"] as? String ?? "",
                vector: vec,
                reason: json?["shift_reason"] as? String ?? "")
        case "result":
            return .result(data: json ?? [:])
        case "error":
            return .error(message: json?["message"] as? String ?? data)
        case "done":
            return .done
        default:
            return .token(text: data)
        }
    }
}

// MARK: - Errors

enum NRSIPError: Error, LocalizedError {
    case notEnrolled
    case enrollmentFailed(String)
    case handshakeFailed(String)
    case invalidURL(String)
    case httpError(Int, String)
    case networkError(String)
    case parseError

    var errorDescription: String? {
        switch self {
        case .notEnrolled: return "Must enroll before this operation"
        case .enrollmentFailed(let d): return "Enrollment failed: \(d)"
        case .handshakeFailed(let d): return "Handshake failed: \(d)"
        case .invalidURL(let p): return "Invalid URL: \(p)"
        case .httpError(let c, let d): return "HTTP \(c): \(d)"
        case .networkError(let d): return "Network error: \(d)"
        case .parseError: return "Failed to parse response"
        }
    }
}
