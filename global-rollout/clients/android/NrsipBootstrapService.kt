package ai.velariq.prism.nrs

import android.util.Base64
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.Locale
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.MessageDigest
import java.security.SecureRandom
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

class NrsipBootstrapClient(
    private val edgeUrl: String,
    private val region: String
) {
    companion object {
        private const val VELA_PREFIX_HIGH = 0x2620_BE1AL
        private val JSON_TYPE = "application/json".toMediaType()
    }

    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(10, TimeUnit.SECONDS)
        .build()

    var nodeId: String = ""; private set
    var ipv6Overlay: String = ""; private set
    var oqsProvider: String = ""; private set
    var sessionId: String = ""; private set

    private var pubkeyHex = ""
    private var signingKey = ""
    private var expiresAtMs = 0L
    private var mlKemPublic = ""
    private var x25519Public = ""
    private val sequenceCounter = AtomicInteger(0)

    fun generateIdentity(savedNodeId: String? = null) {
        nodeId = savedNodeId ?: "nrs-android-${randomHex(8)}"
        val entityId = SecureRandom().nextInt(Int.MAX_VALUE).toLong() and 0xFFFFFFFFL
        val regionId = regionIdFor(region)
        ipv6Overlay = formatNrsipIpv6(0x0001L, regionId, 0L, entityId)

        val (signingPubHex, ephemeralPubHex) = generateOrLoadKeys()
        pubkeyHex = signingPubHex
        x25519Public = ephemeralPubHex
        mlKemPublic = deriveKemPlaceholder(ephemeralPubHex)
        oqsProvider = "android-keystore-p256"
    }

    private fun generateOrLoadKeys(): Pair<String, String> {
        val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val alias = "nrs_signing_key"

        if (!keyStore.containsAlias(alias)) {
            val spec = KeyGenParameterSpec.Builder(
                alias,
                KeyProperties.PURPOSE_SIGN or KeyProperties.PURPOSE_VERIFY
            )
                .setDigests(KeyProperties.DIGEST_SHA256)
                .setAlgorithmParameterSpec(java.security.spec.ECGenParameterSpec("secp256r1"))
                .build()
            KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, "AndroidKeyStore")
                .apply { initialize(spec) }
                .generateKeyPair()
        }

        val entry = keyStore.getEntry(alias, null) as KeyStore.PrivateKeyEntry
        val pubKey = entry.certificate.publicKey.encoded
        val pubKeyHex = pubKey.joinToString("") { "%02x".format(it) }

        val ephemeralHex = try {
            val ephemeral = KeyPairGenerator.getInstance("X25519").generateKeyPair()
            ephemeral.public.encoded.joinToString("") { "%02x".format(it) }
        } catch (_: Exception) {
            val fallback = KeyPairGenerator.getInstance("EC").apply {
                initialize(java.security.spec.ECGenParameterSpec("secp256r1"))
            }.generateKeyPair()
            fallback.public.encoded.joinToString("") { "%02x".format(it) }
        }

        return Pair(pubKeyHex, ephemeralHex)
    }

    fun enroll() {
        val challengeResp = httpPost("$edgeUrl/v1/challenge?node_id=$nodeId", "{}")
        val challenge = JSONObject(challengeResp).getString("challenge")
        val sig = hmacSha256(pubkeyHex.toByteArray(), "$challenge$pubkeyHex".toByteArray())

        val body = JSONObject().apply {
            put("node_id", nodeId)
            put("platform", "android")
            put("region", region)
            put("overlay_ip", ipv6Overlay)
            put("pubkey", pubkeyHex)
            put("challenge_response", sig)
        }
        httpPost("$edgeUrl/v1/enroll", body.toString())
    }

    fun handshake() {
        val body = JSONObject().apply {
            put("node_id", nodeId)
            put("offered_bundles", JSONArray(listOf(
                "X25519_P256_HMAC", "MLKEM1024_X25519_DILITHIUM3"
            )))
            put("ml_kem_public", mlKemPublic)
            put("x25519_public", x25519Public)
            put("client_nonce", randomHex(16))
            put("client_time_ms", System.currentTimeMillis())
            put("platform", "android")
        }
        val resp = JSONObject(httpPost("$edgeUrl/v1/handshake", body.toString()))
        sessionId = resp.getString("session_id")
        expiresAtMs = resp.getLong("expires_at_ms")
        val serverKey = resp.optString("signing_key", "")
        if (serverKey.isEmpty()) {
            android.util.Log.e("NRSIP", "Handshake response missing signing_key — re-enrolling")
            throw RuntimeException("Handshake failed: server did not provide signing_key")
        }
        signingKey = serverKey
    }

    fun reEnroll() {
        android.util.Log.d("NRSIP", "Re-enrolling after 403...")
        enroll()
        handshake()
        android.util.Log.d("NRSIP", "Re-enrollment complete, session=$sessionId")
    }

    fun heartbeat() {
        val body = JSONObject().apply {
            put("node_id", nodeId)
            put("overlay_ip", ipv6Overlay)
        }
        try {
            httpPost("$edgeUrl/v1/heartbeat", body.toString())
        } catch (e: RuntimeException) {
            if (e.message?.contains("HTTP 403") == true || e.message?.contains("HTTP 404") == true) {
                reEnroll()
            } else throw e
        }
        refreshIfNeeded()
    }

    fun sendQuery(
        query: String,
        domain: String = "general",
        mode: String? = null,
        capabilities: Map<String, Any>? = null,
        locale: String? = null,
        constructId: String? = null,
        impulseId: String? = null,
        impulseType: String? = null,
        conversationHistory: List<JSONObject> = emptyList()
    ): String {
        refreshIfNeeded()
        val localeTag = locale ?: Locale.getDefault().toLanguageTag()
        val capMap: Map<String, Any> = when {
            capabilities == null -> mapOf(
                "web_search" to true,
                "research" to false,
                "vlt_memory" to true,
                "ironclad" to true,
                "style" to "Normal",
                "tool_access" to "Auto",
                "locale" to localeTag
            )
            else -> capabilities.toMutableMap().apply {
                if (!containsKey("locale")) put("locale", localeTag)
            }
        }
        val payload = JSONObject().apply {
            put("query", query)
            put("domain", domain)
            put("mode_override", mode ?: "")
            put("capabilities", jsonObjectFromMap(capMap))
            put("locale", localeTag)
            if (conversationHistory.isNotEmpty()) {
                put("messages", JSONArray().apply {
                    conversationHistory.forEach { put(it) }
                })
            }
            constructId?.takeIf { it.isNotEmpty() }?.let { put("construct_id", it) }
            impulseId?.takeIf { it.isNotEmpty() }?.let { put("impulse_id", it) }
            impulseType?.takeIf { it.isNotEmpty() }?.let { put("impulse_type", it) }
        }
        val packet = buildPacket("query", payload)
        return httpPost("$edgeUrl/v1/packet", packet.toString())
    }

    private fun jsonObjectFromMap(map: Map<String, Any>): JSONObject {
        val o = JSONObject()
        for ((k, v) in map) {
            when (v) {
                is Boolean -> o.put(k, v)
                is Int -> o.put(k, v)
                is Long -> o.put(k, v)
                is Double -> o.put(k, v)
                is String -> o.put(k, v)
                else -> o.put(k, v.toString())
            }
        }
        return o
    }

    fun sendMedia(
        mediaType: String, mediaData: ByteArray,
        domain: String = "general", caption: String? = null
    ): String {
        refreshIfNeeded()
        val payload = JSONObject().apply {
                put("media_type", mediaType)
                put("domain", domain)
            if (!caption.isNullOrBlank()) put("query", caption)
            }
        val packet = buildPacket("media", payload).apply {
            put("media_type", mediaType)
            put("media_data", Base64.encodeToString(mediaData, Base64.NO_WRAP))
            put("domain", domain)
            put("mode_override", "")
            if (!caption.isNullOrBlank()) put("query", caption)
        }
        return httpPost("$edgeUrl/v1/media", packet.toString())
    }

    fun sendStream(
        streamId: String, segmentIndex: Int,
        mediaType: String, mediaData: ByteArray, domain: String = "general"
    ): String {
        refreshIfNeeded()
        val payload = JSONObject().apply {
                put("stream_id", streamId)
                put("segment_index", segmentIndex)
                put("media_type", mediaType)
                put("domain", domain)
            }
        val packet = buildPacket("stream", payload).apply {
            put("stream_id", streamId)
            put("segment_index", segmentIndex)
            put("media_type", mediaType)
            put("media_data", Base64.encodeToString(mediaData, Base64.NO_WRAP))
            put("domain", domain)
            put("mode_override", "")
        }
        return httpPost("$edgeUrl/v1/process-stream", packet.toString())
    }

    // MARK: Cognitive API

    fun think(query: String, domain: String = "general"): String {
        refreshIfNeeded()
        val payload = JSONObject().apply {
            put("query", query)
            put("domain", domain)
            put("session_id", sessionId)
            put("user_id", nodeId)
        }
        val packet = buildPacket("think", payload)
        return httpPost("$edgeUrl/v1/think", packet.toString())
    }

    fun thinkStream(
        query: String,
        onChunk: (String) -> Unit,
        onComplete: (JSONObject?) -> Unit
    ) {
        refreshIfNeeded()
        val payload = JSONObject().apply {
            put("query", query)
                    put("node_id", nodeId)
            put("session_id", sessionId)
        }
        val packet = buildPacket("think", payload)
        val reqBuilder = Request.Builder()
            .url("$edgeUrl/v1/think-stream")
            .addHeader("Accept", "text/event-stream")
            .post(packet.toString().toRequestBody(JSON_TYPE))
        if (signingKey.isNotEmpty()) {
            reqBuilder.addHeader("Authorization", "Bearer $signingKey")
        }
        val request = reqBuilder.build()

        val sseClient = OkHttpClient.Builder()
            .readTimeout(5, TimeUnit.MINUTES)
            .build()

        var resultJson: JSONObject? = null
        sseClient.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                onChunk("[Error: HTTP ${response.code}]")
                onComplete(null)
                return
            }
            val source = response.body?.source() ?: run { onComplete(null); return }
            var currentEvent = ""
            var currentData = ""
            while (!source.exhausted()) {
                val line = source.readUtf8Line() ?: break
                when {
                    line.startsWith("event: ") -> currentEvent = line.removePrefix("event: ")
                    line.startsWith("data: ") -> currentData = line.removePrefix("data: ")
                    line.isEmpty() && (currentEvent.isNotEmpty() || currentData.isNotEmpty()) -> {
                        if (currentData == "[DONE]") { onComplete(resultJson); return }
                        val eventType = if (currentEvent.isNotEmpty()) currentEvent else {
                            val json = try { JSONObject(currentData) } catch (_: Exception) { null }
                            json?.optString("type", json.optString("phase", "token")) ?: "token"
                        }
                        when (eventType) {
                            "token" -> {
                                val json = try { JSONObject(currentData) } catch (_: Exception) { null }
                                onChunk(json?.optString("text", currentData) ?: currentData)
                            }
                            "thinking" -> {
                                val json = try { JSONObject(currentData) } catch (_: Exception) { null }
                                onChunk("[thinking: ${json?.optString("phase", "")}]")
                            }
                            "result" -> resultJson = try { JSONObject(currentData) } catch (_: Exception) { null }
                            "done" -> { onComplete(resultJson); return }
                        }
                        currentEvent = ""
                        currentData = ""
                    }
                }
            }
            onComplete(resultJson)
        }
    }

    fun webThink(query: String, domain: String = "general"): String {
        refreshIfNeeded()
        val payload = JSONObject().apply {
            put("query", query)
            put("domain", domain)
            put("session_id", sessionId)
            put("user_id", nodeId)
        }
        val packet = buildPacket("web-think", payload)
        return httpPost("$edgeUrl/v1/web-think", packet.toString())
    }

    fun research(topic: String, maxQueries: Int = 5): String {
        refreshIfNeeded()
        val payload = JSONObject().apply {
            put("topic", topic)
            put("max_queries", maxQueries)
        }
        val packet = buildPacket("research", payload)
        return httpPost("$edgeUrl/v1/research", packet.toString())
    }

    private fun buildPacket(type: String, payload: JSONObject): JSONObject {
        val seq = sequenceCounter.incrementAndGet()
        val nowMs = System.currentTimeMillis()
        val nonce = sha256("$nodeId:$seq:$nowMs".toByteArray()).take(32)

        // AES-256-GCM encryption of payload using session signing key
        var ciphertext = ""
        var aesTag = ""
        if (signingKey.isNotEmpty()) {
            try {
                val keyBytes = if (signingKey.length >= 32) signingKey.toByteArray().copyOf(32)
                    else MessageDigest.getInstance("SHA-256").digest(signingKey.toByteArray())
                val cipher = javax.crypto.Cipher.getInstance("AES/GCM/NoPadding")
                val nonceBytes = nonce.toByteArray().copyOf(12)
                val spec = javax.crypto.spec.GCMParameterSpec(128, nonceBytes)
                cipher.init(javax.crypto.Cipher.ENCRYPT_MODE,
                    javax.crypto.spec.SecretKeySpec(keyBytes, "AES"), spec)
                val encrypted = cipher.doFinal(payload.toString().toByteArray())
                val ctLen = encrypted.size - 16
                ciphertext = Base64.encodeToString(encrypted.copyOf(ctLen), Base64.NO_WRAP)
                aesTag = Base64.encodeToString(encrypted.copyOfRange(ctLen, encrypted.size), Base64.NO_WRAP)
            } catch (_: Exception) {
                ciphertext = ""
                aesTag = ""
            }
        }

        // HMAC-SHA256 tag or AES-GCM tag for integrity
        val tag = if (aesTag.isNotEmpty()) aesTag else packetTag(1, seq, nonce, "")

        // Client-origin hop record
        val hopHash = packetTag(1, seq, nonce, nodeId)
        val clientHop = JSONObject().apply {
            put("hop_index", 0); put("address", nodeId)
            put("prev_hop_hash", ""); put("hop_hash", hopHash)
            put("signature", packetTag(1, seq, hopHash, nonce))
            put("timestamp_ms", nowMs); put("region", "client")
        }

        return JSONObject().apply {
            put("version", 1); put("sequence", seq); put("issued_at_ms", nowMs)
            put("source", nodeId); put("destination", "nrs-worker-pool")
            put("packet_type", type); put("nonce", nonce); put("ciphertext", ciphertext)
            put("tag", tag); put("session_id", sessionId)
            put("hop_chain", JSONArray().put(clientHop)); put("ttl_hops", 8)
            put("validation_tier", "T1"); put("payload", payload)
        }
    }

    private fun refreshIfNeeded() {
        if (System.currentTimeMillis() > expiresAtMs - 60_000) handshake()
    }

    private fun regionIdFor(region: String): Long = when (region.lowercase()) {
        "me-gulf" -> 0x0001L; "na-east", "us-central1", "us-east1" -> 0x0002L
        "apac" -> 0x0003L; "eu-west" -> 0x0004L; "na-west", "us-west1" -> 0x0005L
        "latam" -> 0x0006L; "africa" -> 0x0007L; else -> 0x0002L
    }

    private fun formatNrsipIpv6(provider: Long, region: Long, crease: Long, neuron: Long): String {
        val w = longArrayOf(
            (VELA_PREFIX_HIGH shr 16) and 0xFFFF,
            VELA_PREFIX_HIGH and 0xFFFF,
            provider and 0xFFFF, region and 0xFFFF,
            (crease shr 16) and 0xFFFF, crease and 0xFFFF,
            (neuron shr 16) and 0xFFFF, neuron and 0xFFFF
        )
        return w.joinToString(":") { it.toString(16) }
    }

    private fun sha256(data: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(data).toHex()

    private fun hmacSha256(key: ByteArray, data: ByteArray): String {
        val mac = javax.crypto.Mac.getInstance("HmacSHA256")
        mac.init(javax.crypto.spec.SecretKeySpec(key, "HmacSHA256"))
        return mac.doFinal(data).toHex()
    }

    private fun deriveKemPlaceholder(x25519Hex: String): String {
        val mac = javax.crypto.Mac.getInstance("HmacSHA256")
        mac.init(javax.crypto.spec.SecretKeySpec(
            "nrsip-kem-derive-v1".toByteArray(), "HmacSHA256"))
        return mac.doFinal(x25519Hex.toByteArray()).toHex()
    }

    private fun packetTag(version: Int, sequence: Int, nonce: String, ciphertext: String): String {
        return sha256("$version:$sequence:$nonce:$ciphertext".toByteArray())
    }

    private fun httpPost(url: String, body: String): String {
        val backoffMs = longArrayOf(1_000L, 2_000L, 4_000L)
        var lastError: Exception? = null
        for (attempt in 0 until 3) {
            lastError = null
            try {
                val builder = Request.Builder().url(url)
            .post(body.toRequestBody(JSON_TYPE))
                if (signingKey.isNotEmpty()) {
                    builder.addHeader("Authorization", "Bearer $signingKey")
                }
                val request = builder.build()
                httpClient.newCall(request).execute().use { resp ->
                    val respBody = resp.body?.string() ?: ""
                    when {
                        resp.isSuccessful -> return respBody
                        resp.code in 400..499 ->
                            throw RuntimeException("HTTP ${resp.code}: $respBody")
                        resp.code >= 500 ->
                            lastError = RuntimeException("HTTP ${resp.code}: $respBody")
                        else ->
                            throw RuntimeException("HTTP ${resp.code}: $respBody")
                    }
                }
            } catch (e: IOException) {
                lastError = e
            }
            if (attempt == 2) throw lastError!!
            Thread.sleep(backoffMs[attempt])
        }
        throw lastError ?: RuntimeException("httpPost failed")
    }

    private fun httpGet(url: String): String {
        val builder = Request.Builder().url(url).get()
        if (signingKey.isNotEmpty()) {
            builder.addHeader("Authorization", "Bearer $signingKey")
        }
        val request = builder.build()
        httpClient.newCall(request).execute().use { resp ->
            val respBody = resp.body?.string() ?: ""
            if (!resp.isSuccessful) throw RuntimeException("HTTP ${resp.code}: $respBody")
            return respBody
        }
    }

    private fun httpGetWithAuth(url: String, token: String): String {
        val builder = Request.Builder().url(url).get()
            .addHeader("X-GitHub-Token", token)
        if (signingKey.isNotEmpty()) {
            builder.addHeader("Authorization", "Bearer $signingKey")
        }
        httpClient.newCall(builder.build()).execute().use { resp ->
            val respBody = resp.body?.string() ?: ""
            if (!resp.isSuccessful) throw RuntimeException("HTTP ${resp.code}: $respBody")
            return respBody
        }
    }

    private fun httpDelete(url: String): String {
        val builder = Request.Builder().url(url).delete()
        if (signingKey.isNotEmpty()) {
            builder.addHeader("Authorization", "Bearer $signingKey")
        }
        httpClient.newCall(builder.build()).execute().use { resp ->
            return resp.body?.string() ?: ""
        }
    }

    private fun httpPut(url: String, body: String): String {
        val builder = Request.Builder().url(url)
            .put(body.toRequestBody(JSON_TYPE))
        if (signingKey.isNotEmpty()) {
            builder.addHeader("Authorization", "Bearer $signingKey")
        }
        httpClient.newCall(builder.build()).execute().use { resp ->
            val respBody = resp.body?.string() ?: ""
            if (!resp.isSuccessful) throw RuntimeException("HTTP ${resp.code}: $respBody")
            return respBody
        }
    }

    // ── Construct/Impulse Server Sync ──

    fun createServerConstruct(name: String, description: String,
                              impulseTemplates: List<String>,
                              userId: String = "default"): JSONObject {
        val body = JSONObject().apply {
            put("name", name)
            put("description", description)
            put("impulse_templates", JSONArray(impulseTemplates))
        }
        val raw = httpPost("$edgeUrl/v1/constructs?user_id=$userId", body.toString())
        return JSONObject(raw)
    }

    fun fetchConstructs(userId: String = "default"): JSONArray {
        val raw = httpGet("$edgeUrl/v1/constructs?user_id=$userId")
        val resp = JSONObject(raw)
        return resp.optJSONArray("items") ?: JSONArray()
    }

    fun deleteServerConstruct(constructId: String, userId: String = "default") {
        httpDelete("$edgeUrl/v1/constructs/$constructId?user_id=$userId")
    }

    fun addServerImpulse(constructId: String, name: String, template: String,
                         purpose: String, userId: String = "default"): JSONObject {
        val body = JSONObject().apply {
            put("name", name)
            put("template", template)
            put("purpose", purpose)
            put("is_active", true)
        }
        val raw = httpPost(
            "$edgeUrl/v1/constructs/$constructId/impulses?user_id=$userId",
            body.toString()
        )
        return JSONObject(raw)
    }

    fun deleteServerImpulse(constructId: String, impulseId: String,
                            userId: String = "default") {
        httpDelete("$edgeUrl/v1/constructs/$constructId/impulses/$impulseId?user_id=$userId")
    }

    // ── Wallet & Payment Methods ──

    fun fetchWallet(userId: String): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/wallet/$userId"))

    fun fetchTransactionHistory(userId: String, limit: Int = 50, offset: Int = 0): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/wallet/$userId/history?limit=$limit&offset=$offset"))

    fun fetchExchangeRates(base: String = "USD"): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/wallet/rates?base=$base"))

    fun fetchCurrencies(): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/wallet/currencies"))

    fun fetchPricing(): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/wallet/pricing"))

    fun walletDeposit(userId: String, amount: Double, currency: String,
                      paymentMethod: String): JSONObject {
        val body = JSONObject().apply {
            put("user_id", userId)
            put("amount", amount)
            put("currency", currency)
            put("payment_method", paymentMethod)
        }
        return JSONObject(httpPost("$edgeUrl/v1/wallet/deposit", body.toString()))
    }

    fun walletWithdraw(userId: String, amount: Double, currency: String): JSONObject {
        val body = JSONObject().apply {
            put("user_id", userId)
            put("amount", amount)
            put("currency", currency)
        }
        return JSONObject(httpPost("$edgeUrl/v1/wallet/withdraw", body.toString()))
    }

    fun walletTransfer(fromUser: String, toUser: String, amount: Double,
                       fromCurrency: String, toCurrency: String, note: String): JSONObject {
        val body = JSONObject().apply {
            put("from_user", fromUser)
            put("to_user", toUser)
            put("amount", amount)
            put("from_currency", fromCurrency)
            put("to_currency", toCurrency)
            put("note", note)
        }
        return JSONObject(httpPost("$edgeUrl/v1/wallet/transfer", body.toString()))
    }

    fun walletExchange(userId: String, amount: Double,
                       fromCurrency: String, toCurrency: String): JSONObject {
        val body = JSONObject().apply {
            put("user_id", userId)
            put("amount", amount)
            put("from_currency", fromCurrency)
            put("to_currency", toCurrency)
        }
        return JSONObject(httpPost("$edgeUrl/v1/wallet/exchange", body.toString()))
    }

    fun fetchPaymentMethods(userId: String): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/payment-methods/$userId"))

    fun setupCardIntent(userId: String): JSONObject {
        val body = JSONObject().apply { put("user_id", userId) }
        return JSONObject(httpPost("$edgeUrl/v1/payment-methods/setup-card", body.toString()))
    }

    fun saveCard(userId: String, paymentMethodId: String, brand: String,
                 lastFour: String, expMonth: Int, expYear: Int): JSONObject {
        val body = JSONObject().apply {
            put("user_id", userId)
            put("payment_method_id", paymentMethodId)
            put("brand", brand)
            put("last_four", lastFour)
            put("exp_month", expMonth)
            put("exp_year", expYear)
        }
        return JSONObject(httpPost("$edgeUrl/v1/payment-methods/save-card", body.toString()))
    }

    fun plaidLinkToken(userId: String): JSONObject {
        val body = JSONObject().apply { put("user_id", userId) }
        return JSONObject(httpPost("$edgeUrl/v1/payment-methods/plaid-link", body.toString()))
    }

    fun plaidExchange(userId: String, publicToken: String, accountId: String,
                      institutionName: String, accountMask: String): JSONObject {
        val body = JSONObject().apply {
            put("user_id", userId)
            put("public_token", publicToken)
            put("account_id", accountId)
            put("institution_name", institutionName)
            put("account_mask", accountMask)
        }
        return JSONObject(httpPost("$edgeUrl/v1/payment-methods/plaid-exchange", body.toString()))
    }

    fun processGooglePay(userId: String, tokenData: String,
                         amount: Double, currency: String): JSONObject {
        val body = JSONObject().apply {
            put("user_id", userId)
            put("token_data", tokenData)
            put("amount", amount)
            put("currency", currency)
        }
        return JSONObject(httpPost("$edgeUrl/v1/payment-methods/google-pay", body.toString()))
    }

    fun removePaymentMethod(userId: String, methodId: String): JSONObject {
        val raw = httpDelete("$edgeUrl/v1/payment-methods/$methodId?user_id=$userId")
        return if (raw.isNotEmpty()) JSONObject(raw) else JSONObject()
    }

    fun setDefaultPaymentMethod(userId: String, methodId: String): JSONObject =
        JSONObject(httpPut(
            "$edgeUrl/v1/payment-methods/$methodId/default?user_id=$userId",
            "{}"
        ))

    fun fetchBillingSubscription(userId: String): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/billing/subscription?user_id=$userId"))

    fun fetchBillingUsage(userId: String): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/billing/usage?user_id=$userId"))

    // GitHub

    fun gitHubConnect(): JSONObject =
        JSONObject(httpGet("$edgeUrl/v1/github/connect"))

    fun gitHubListRepos(token: String): JSONObject =
        JSONObject(httpGetWithAuth("$edgeUrl/v1/github/repos", token))

    fun gitHubCreateRepo(name: String, isPrivate: Boolean, description: String, token: String): JSONObject {
        val body = JSONObject().apply {
            put("name", name); put("private", isPrivate)
            put("description", description); put("token", token)
        }
        return JSONObject(httpPost("$edgeUrl/v1/github/create-repo", body.toString()))
    }

    fun gitHubPush(localPath: String, remoteUrl: String, branch: String,
                    commitMsg: String, token: String): JSONObject {
        val body = JSONObject().apply {
            put("local_path", localPath); put("remote_url", remoteUrl)
            put("branch", branch); put("commit_msg", commitMsg); put("token", token)
        }
        return JSONObject(httpPost("$edgeUrl/v1/github/push", body.toString()))
    }

    // ── SSE Streaming ──

    sealed class SSEvent {
        data class Thinking(val phase: String, val content: String = "") : SSEvent()
        data class Token(val text: String) : SSEvent()
        data class Phase(val phase: String, val detail: String) : SSEvent()
        data class Meta(val trustLevel: String, val confidence: Double) : SSEvent()
        data class ModeShift(val mode: String, val vector: Map<String, Double>, val reason: String) : SSEvent()
        data class Result(val data: JSONObject) : SSEvent()
        data class Error(val message: String) : SSEvent()
        object Done : SSEvent()
    }

    fun sendQueryStream(
        query: String,
        domain: String = "general",
        mode: String? = null,
        capabilities: Map<String, Any> = emptyMap(),
        locale: String = "en",
        payloadExtras: Map<String, Any> = emptyMap(),
        conversationHistory: List<JSONObject> = emptyList(),
        onEvent: (SSEvent) -> Unit
    ) {
        val payload = JSONObject().apply {
            put("query", query)
            put("domain", domain)
            put("mode_override", mode ?: "")
            put("capabilities", JSONObject(capabilities))
            put("locale", locale)
            if (conversationHistory.isNotEmpty()) {
                put("messages", JSONArray().apply {
                    conversationHistory.forEach { put(it) }
                })
            }
            payloadExtras.forEach { (k, v) -> put(k, v) }
        }
        refreshIfNeeded()
        val body = buildPacket("query", payload)

        val sseReqBuilder = Request.Builder()
            .url("$edgeUrl/v1/process-sse")
            .addHeader("Accept", "text/event-stream")
            .post(body.toString().toRequestBody("application/json".toMediaType()))
        if (signingKey.isNotEmpty()) {
            sseReqBuilder.addHeader("Authorization", "Bearer $signingKey")
        }
        val request = sseReqBuilder.build()

        val sseClient = OkHttpClient.Builder()
            .readTimeout(5, TimeUnit.MINUTES)
            .build()

        var resp = sseClient.newCall(request).execute()
        if (resp.code == 403 || resp.code == 404) {
            resp.close()
            android.util.Log.d("NRSIP", "SSE got ${resp.code}, attempting re-enrollment...")
            reEnroll()
            val retryPayload = JSONObject().apply {
                put("query", query); put("domain", domain)
                put("mode_override", mode ?: "")
                put("capabilities", JSONObject(capabilities))
                put("locale", locale)
                if (conversationHistory.isNotEmpty()) {
                    put("messages", JSONArray().apply { conversationHistory.forEach { put(it) } })
                }
                payloadExtras.forEach { (k, v) -> put(k, v) }
            }
            val retryBody = buildPacket("query", retryPayload)
            val retryReqBuilder = Request.Builder()
                .url("$edgeUrl/v1/process-sse")
                .addHeader("Accept", "text/event-stream")
                .post(retryBody.toString().toRequestBody("application/json".toMediaType()))
            if (signingKey.isNotEmpty()) {
                retryReqBuilder.addHeader("Authorization", "Bearer $signingKey")
            }
            resp = sseClient.newCall(retryReqBuilder.build()).execute()
        }
        resp.use { response ->
            if (!response.isSuccessful) {
                onEvent(SSEvent.Error("HTTP ${response.code}"))
                onEvent(SSEvent.Done)
                return
            }
            val source = response.body?.source() ?: return
            var currentEvent = ""
            var currentData = ""

            while (!source.exhausted()) {
                val line = source.readUtf8Line() ?: break
                when {
                    line.startsWith("event: ") -> currentEvent = line.removePrefix("event: ")
                    line.startsWith("data: ") -> currentData = line.removePrefix("data: ")
                    line.isEmpty() && currentEvent.isNotEmpty() -> {
                        val evt = parseSSEvent(currentEvent, currentData)
                        onEvent(evt)
                        if (evt is SSEvent.Done) return
                        currentEvent = ""
                        currentData = ""
                    }
                }
            }
            onEvent(SSEvent.Done)
        }
    }

    private fun parseSSEvent(event: String, data: String): SSEvent {
        val json = try { JSONObject(data) } catch (_: Exception) { null }
        return when (event) {
            "thinking" -> SSEvent.Thinking(
                json?.optString("phase", "reasoning") ?: "reasoning",
                json?.optString("content", "") ?: ""
            )
            "token" -> SSEvent.Token(json?.optString("text", data) ?: data)
            "phase" -> SSEvent.Phase(
                json?.optString("phase", "") ?: "",
                json?.optString("detail", "") ?: ""
            )
            "meta" -> SSEvent.Meta(
                json?.optString("trust_level", "RAW") ?: "RAW",
                json?.optDouble("confidence", 0.5) ?: 0.5
            )
            "mode_shift" -> {
                val vecObj = json?.optJSONObject("mode_vector")
                val vecMap = mutableMapOf<String, Double>()
                vecObj?.keys()?.forEach { k -> vecMap[k] = vecObj.optDouble(k, 0.0) }
                SSEvent.ModeShift(
                    mode = json?.optString("section_mode", "") ?: "",
                    vector = vecMap,
                    reason = json?.optString("shift_reason", "") ?: ""
                )
            }
            "result" -> SSEvent.Result(json ?: JSONObject())
            "error" -> SSEvent.Error(json?.optString("message", data) ?: data)
            "done" -> SSEvent.Done
            else -> SSEvent.Token(data)
        }
    }

    // ── Peer Messaging ──

    fun discoverPeers(exclude: String = ""): JSONObject {
        val path = if (exclude.isEmpty()) "/v1/peer/discover"
                   else "/v1/peer/discover?exclude=$exclude"
        return try {
            JSONObject(httpGet("$edgeUrl$path"))
        } catch (_: Exception) {
            JSONObject().put("peers", org.json.JSONArray())
        }
    }

    fun sendPeerMessage(toNodeId: String, message: String, domain: String = "general"): JSONObject {
        val body = JSONObject().apply {
            put("from_node_id", nodeId)
            put("to_node_id", toNodeId)
            put("message", message)
            put("domain", domain)
        }
        return JSONObject(httpPost("$edgeUrl/v1/peer/send", body.toString()))
    }

    fun pollPeerInbox(): JSONArray {
        return try {
            val resp = JSONObject(httpGet("$edgeUrl/v1/peer/inbox/$nodeId"))
            if (resp.has("messages")) resp.getJSONArray("messages") else JSONArray()
        } catch (_: Exception) {
            JSONArray()
        }
    }

    fun startPeerConversation(peerId: String, topic: String, maxTurns: Int = 6): JSONObject {
        val body = JSONObject().apply {
            put("from_node_id", nodeId)
            put("to_node_id", peerId)
            put("message", topic)
            put("topic", topic)
            put("domain", "general")
            put("max_turns", maxTurns)
        }
        return JSONObject(httpPost("$edgeUrl/v1/peer/converse", body.toString()))
    }

    private fun randomHex(bytes: Int): String {
        val arr = ByteArray(bytes); SecureRandom().nextBytes(arr); return arr.toHex()
    }

    private fun ByteArray.toHex(): String = joinToString("") { "%02x".format(it) }
}
