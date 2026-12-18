import Foundation
import TypeWhisperPluginSDK
import XCTest
@_spi(Testing) import TypeWhisperPluginSDKTesting
@testable import AIMLAPIPlugin

final class AIMLAPIPluginTests: XCTestCase {
    override func tearDown() {
        PluginHTTPClientTestHarness.reset()
        super.tearDown()
    }

    func testDefaultsToGPT41MiniUntilTheUserPicksAModel() throws {
        let host = try PluginTestHostServices()
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)

        XCTAssertEqual(plugin.providerName, "AI/ML API")
        XCTAssertFalse(plugin.isAvailable)
        XCTAssertNil((plugin as? LLMModelSelectable)?.preferredModelId ?? nil)
        XCTAssertEqual((plugin as? LLMModelSelectable)?.defaultModelId ?? nil, "openai/gpt-4.1-mini")
        XCTAssertEqual(plugin.supportedModels.first?.id, "openai/gpt-4.1-mini")

        plugin.selectLLMModel("google/gemini-2.5-flash")

        let reloaded = AIMLAPIPlugin()
        reloaded.activate(host: host)
        XCTAssertEqual(reloaded.selectedLLMModelId, "google/gemini-2.5-flash")
        XCTAssertEqual((reloaded as? LLMModelSelectable)?.preferredModelId ?? nil, "google/gemini-2.5-flash")
    }

    func testProcessSendsOpenAICompatibleChatRequestToAIMLAPI() async throws {
        let host = try PluginTestHostServices(secrets: ["api-key": "test-key"])
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)
        plugin.setLLMTemperatureMode(.custom)
        plugin.setLLMTemperatureValue(0.4)

        let store = PluginHTTPClientSessionStore()
        PluginHTTPClientTestHarness.configure { _ in
            store.makeSession(outcomes: [
                .success(
                    Data(#"{"id":"chatcmpl-1","choices":[{"message":{"content":" cleaned text \n"}}]}"#.utf8),
                    Self.httpResponse(url: "https://api.aimlapi.com/v1/chat/completions", statusCode: 200)
                ),
            ])
        }

        let result = try await plugin.process(systemPrompt: "System prompt", userText: "User text", model: nil)

        XCTAssertEqual(result, "cleaned text")
        let request = try XCTUnwrap(store.sessions.first?.requestedRequests.first)
        XCTAssertEqual(request.httpMethod, "POST")
        XCTAssertEqual(request.url?.absoluteString, "https://api.aimlapi.com/v1/chat/completions")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer test-key")

        let body = try Self.jsonBody(from: request)
        XCTAssertEqual(body["model"] as? String, "openai/gpt-4.1-mini")
        XCTAssertEqual(body["temperature"] as? Double, 0.4)
        let messages = try XCTUnwrap(body["messages"] as? [[String: String]])
        XCTAssertEqual(messages, [
            ["role": "system", "content": "System prompt"],
            ["role": "user", "content": "User text"],
        ])
    }

    func testProcessFailsWithoutAPIKey() async throws {
        let host = try PluginTestHostServices()
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)

        do {
            _ = try await plugin.process(systemPrompt: "s", userText: "u", model: nil)
            XCTFail("Expected notConfigured")
        } catch let error as PluginChatError {
            guard case .notConfigured = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }

    func testModelCatalogKeepsTextChatModelsAndSendsNoKey() async throws {
        let host = try PluginTestHostServices(secrets: ["api-key": "test-key"])
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)

        let catalog = """
        {"data":[
          {"id":"openai/gpt-4.1-mini","type":"openai/chat-completions","info":{"name":"GPT-4.1 Mini"},
           "modalities":{"input":["text","image"],"output":["text"]}},
          {"id":"anthropic/claude-haiku-4.5","type":"openai/chat-completions","info":{"name":"Claude 4.5 Haiku"}},
          {"id":"anthropic/claude-haiku-4.5","type":"anthropic/messages","info":{"name":"Claude 4.5 Haiku"}},
          {"id":"openai/gpt-5.4-image-2","type":"openai/chat-completions","info":{"name":"GPT-5.4 Image 2"},
           "modalities":{"input":["text"],"output":["image"]}},
          {"id":"flux/schnell","type":"openai/image-generations","info":{"name":"FLUX Schnell"}},
          {"id":"text-embedding-3-small","type":"openai/embeddings","info":{"name":"Embedding 3 Small"}},
          {"id":"vendor/no-name","type":"openai/chat-completions"}
        ]}
        """
        let store = PluginHTTPClientSessionStore()
        PluginHTTPClientTestHarness.configure { _ in
            store.makeSession(outcomes: [
                .success(
                    Data(catalog.utf8),
                    Self.httpResponse(url: "https://api.aimlapi.com/v1/models?include=all", statusCode: 200)
                ),
            ])
        }

        let models = await plugin.fetchModels()

        XCTAssertEqual(models, [
            AIMLAPIFetchedModel(id: "anthropic/claude-haiku-4.5", displayName: "Claude 4.5 Haiku"),
            AIMLAPIFetchedModel(id: "openai/gpt-4.1-mini", displayName: "GPT-4.1 Mini"),
            AIMLAPIFetchedModel(id: "vendor/no-name", displayName: nil),
        ])
        let request = try XCTUnwrap(store.sessions.first?.requestedRequests.first)
        XCTAssertEqual(request.url?.absoluteString, "https://api.aimlapi.com/v1/models?include=all")
        XCTAssertNil(request.value(forHTTPHeaderField: "Authorization"), "The public catalog needs no key")

        plugin.setFetchedModels(models)
        XCTAssertEqual(plugin.supportedModels.map(\.displayName), ["Claude 4.5 Haiku", "GPT-4.1 Mini", "vendor/no-name"])
    }

    func testValidateAPIKeyUsesBalanceEndpointOnAIMLAPIHost() async throws {
        let host = try PluginTestHostServices()
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)

        let store = PluginHTTPClientSessionStore()
        PluginHTTPClientTestHarness.configure { _ in
            store.makeSession(outcomes: [
                .success(
                    Data(#"{"balance":1000,"status":"current"}"#.utf8),
                    Self.httpResponse(url: "https://api.aimlapi.com/v1/billing/balance", statusCode: 200)
                ),
            ])
        }

        let isValid = await plugin.validateApiKey("test-key")
        XCTAssertTrue(isValid)
        let request = try XCTUnwrap(store.sessions.first?.requestedRequests.first)
        XCTAssertEqual(request.url?.absoluteString, "https://api.aimlapi.com/v1/billing/balance")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer test-key")
    }

    func testValidateAPIKeyRejectsUnauthorizedAndEmptyKeys() async throws {
        let host = try PluginTestHostServices()
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)

        PluginHTTPClientTestHarness.configure { _ in
            PluginHTTPClientMockSession(outcomes: [
                .success(
                    Data(#"{"title":"Unauthorized","status":401}"#.utf8),
                    Self.httpResponse(url: "https://api.aimlapi.com/v1/billing/balance", statusCode: 401)
                ),
            ])
        }

        let isValid = await plugin.validateApiKey("fixture-token")
        XCTAssertFalse(isValid)
        let isEmptyValid = await plugin.validateApiKey("")
        XCTAssertFalse(isEmptyValid)
    }

    /// A 200 that arrives from another host after a redirect must not count as a valid key.
    func testValidateAPIKeyRejectsAnAnswerRedirectedToAnotherHost() async throws {
        let host = try PluginTestHostServices()
        let plugin = AIMLAPIPlugin()
        plugin.activate(host: host)

        PluginHTTPClientTestHarness.configure { _ in
            PluginHTTPClientMockSession(outcomes: [
                .success(
                    Data(#"{"balance":1}"#.utf8),
                    Self.httpResponse(url: "https://api.aimlapi.com.example.net/v1/billing/balance", statusCode: 200)
                ),
            ])
        }

        let isValid = await plugin.validateApiKey("test-key")
        XCTAssertFalse(isValid)
    }

    func testKeyIsOnlyAttachedToTheExactAIMLAPIHost() throws {
        let trusted = try XCTUnwrap(URL(string: "https://api.aimlapi.com/v1/billing/balance"))
        let request = try XCTUnwrap(AIMLAPIPlugin.authorizedRequest(url: trusted, apiKey: "test-key"))
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer test-key")
        XCTAssertTrue(AIMLAPIPlugin.isTrustedAPIURL(URL(string: "https://API.AIMLAPI.COM/v1/models")))

        let foreign = [
            "http://api.aimlapi.com/v1/billing/balance",
            "https://api.aimlapi.com.example.net/v1/billing/balance",
            "https://example.net/api.aimlapi.com/v1/billing/balance",
            "https://eu.api.aimlapi.com/v1/billing/balance",
            "https://aimlapi.com/v1/billing/balance",
            "https://api.aimlapi.co/v1/billing/balance",
            "https://api.aimlapi.com:8443/v1/billing/balance",
            "https://user:pass@api.aimlapi.com/v1/billing/balance",
            "https://api.aimlapi.com@example.net/v1/billing/balance",
        ]
        for string in foreign {
            let url = try XCTUnwrap(URL(string: string), string)
            XCTAssertFalse(AIMLAPIPlugin.isTrustedAPIURL(url), string)
            XCTAssertNil(AIMLAPIPlugin.authorizedRequest(url: url, apiKey: "test-key"), string)
        }
    }

    func testEndpointsAreFixedToTheAIMLAPIHost() {
        for endpoint in [AIMLAPIPlugin.baseURL + "/v1/chat/completions", AIMLAPIPlugin.modelsURL, AIMLAPIPlugin.keyCheckURL] {
            XCTAssertTrue(AIMLAPIPlugin.isTrustedAPIURL(URL(string: endpoint)), endpoint)
        }
    }

    private static func jsonBody(from request: URLRequest) throws -> [String: Any] {
        let data = try XCTUnwrap(request.httpBody)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    private static func httpResponse(url: String, statusCode: Int) -> HTTPURLResponse {
        HTTPURLResponse(
            url: URL(string: url)!,
            statusCode: statusCode,
            httpVersion: nil,
            headerFields: nil
        )!
    }
}
