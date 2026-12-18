import Foundation
import SwiftUI
import TypeWhisperPluginSDK

// MARK: - Plugin Entry Point

/// AI/ML API (https://aimlapi.com) serves chat models from OpenAI, Anthropic,
/// Google, DeepSeek, Mistral and others behind one OpenAI-compatible endpoint
/// and one API key. The plugin uses it as an LLM provider for prompts and
/// post-processing. The key is only ever attached to requests for the fixed
/// `https://api.aimlapi.com` host.
@objc(AIMLAPIPlugin)
final class AIMLAPIPlugin: NSObject, LLMProviderPlugin, LLMTemperatureControllableProvider, LLMModelSelectable, @unchecked Sendable {
    static let pluginId = "com.typewhisper.aimlapi"
    static let pluginName = "AI/ML API"

    static let apiHost = "api.aimlapi.com"
    static let baseURL = "https://\(apiHost)"
    /// The public model catalog. It needs no key, so the catalog request never
    /// carries one.
    static let modelsURL = "\(baseURL)/v1/models?include=all"
    /// Answers 200 for a valid key and 401 otherwise.
    static let keyCheckURL = "\(baseURL)/v1/billing/balance"
    static let apiKeysURL = "https://aimlapi.com/app/keys"
    /// The catalog `type` of models served by `/v1/chat/completions`.
    static let chatCompletionsType = "openai/chat-completions"
    static let defaultModelIdValue = "openai/gpt-4.1-mini"

    private enum StorageKeys {
        static let apiKey = "api-key"
        static let selectedLLMModel = "selectedLLMModel"
        static let llmTemperatureMode = "llmTemperatureMode"
        static let llmTemperatureValue = "llmTemperatureValue"
        static let fetchedModels = "fetchedModels"
    }

    fileprivate var host: HostServices?
    fileprivate var _apiKey: String?
    fileprivate var _selectedLLMModelId: String?
    fileprivate var _llmTemperatureModeRaw: String = PluginLLMTemperatureMode.providerDefault.rawValue
    fileprivate var _llmTemperatureValue: Double = 0.3
    fileprivate var _fetchedModels: [AIMLAPIFetchedModel] = []

    private let chatHelper = PluginOpenAIChatHelper(baseURL: AIMLAPIPlugin.baseURL)

    required override init() {
        super.init()
    }

    func activate(host: HostServices) {
        self.host = host
        _apiKey = host.loadSecret(key: StorageKeys.apiKey)
        if let data = host.userDefault(forKey: StorageKeys.fetchedModels) as? Data,
           let models = try? JSONDecoder().decode([AIMLAPIFetchedModel].self, from: data) {
            _fetchedModels = models
        }
        _selectedLLMModelId = host.userDefault(forKey: StorageKeys.selectedLLMModel) as? String
        _llmTemperatureModeRaw = host.userDefault(forKey: StorageKeys.llmTemperatureMode) as? String
            ?? PluginLLMTemperatureMode.providerDefault.rawValue
        _llmTemperatureValue = host.userDefault(forKey: StorageKeys.llmTemperatureValue) as? Double
            ?? 0.3
    }

    func deactivate() {
        host = nil
    }

    // MARK: - LLMProviderPlugin

    var providerName: String { Self.pluginName }

    var isAvailable: Bool {
        guard let key = _apiKey else { return false }
        return !key.isEmpty
    }

    static let fallbackModels: [PluginModelInfo] = [
        PluginModelInfo(id: "openai/gpt-4.1-mini", displayName: "GPT-4.1 Mini"),
        PluginModelInfo(id: "openai/gpt-5.4-mini", displayName: "GPT-5.4 Mini"),
        PluginModelInfo(id: "google/gemini-2.5-flash", displayName: "Gemini 2.5 Flash"),
        PluginModelInfo(id: "anthropic/claude-haiku-4.5", displayName: "Claude 4.5 Haiku"),
    ]

    var supportedModels: [PluginModelInfo] {
        if _fetchedModels.isEmpty {
            return Self.fallbackModels
        }
        return _fetchedModels.map { PluginModelInfo(id: $0.id, displayName: $0.displayName ?? $0.id) }
    }

    func process(systemPrompt: String, userText: String, model: String?) async throws -> String {
        try await process(
            systemPrompt: systemPrompt,
            userText: userText,
            model: model,
            temperatureDirective: .inheritProviderSetting
        )
    }

    func process(
        systemPrompt: String,
        userText: String,
        model: String?,
        temperatureDirective: PluginLLMTemperatureDirective
    ) async throws -> String {
        guard let apiKey = _apiKey, !apiKey.isEmpty else {
            throw PluginChatError.notConfigured
        }
        return try await chatHelper.process(
            apiKey: apiKey,
            model: llmModelId(for: model),
            systemPrompt: systemPrompt,
            userText: userText,
            temperature: providerTemperatureDirective.resolvedTemperature(applying: temperatureDirective)
        )
    }

    private func llmModelId(for model: String?) -> String {
        model ?? _selectedLLMModelId ?? Self.defaultModelIdValue
    }

    func selectLLMModel(_ modelId: String) {
        _selectedLLMModelId = modelId
        host?.setUserDefault(modelId, forKey: StorageKeys.selectedLLMModel)
    }

    var selectedLLMModelId: String? { _selectedLLMModelId }
    @objc var preferredModelId: String? { _selectedLLMModelId }
    @objc var defaultModelId: String? { Self.defaultModelIdValue }
    var llmTemperatureMode: PluginLLMTemperatureMode {
        PluginLLMTemperatureMode(rawValue: _llmTemperatureModeRaw) ?? .providerDefault
    }
    var llmTemperatureValue: Double { _llmTemperatureValue }
    fileprivate var providerTemperatureDirective: PluginLLMTemperatureDirective {
        PluginLLMTemperatureDirective(mode: llmTemperatureMode, value: _llmTemperatureValue)
    }

    func setLLMTemperatureMode(_ mode: PluginLLMTemperatureMode) {
        _llmTemperatureModeRaw = mode.rawValue
        host?.setUserDefault(mode.rawValue, forKey: StorageKeys.llmTemperatureMode)
    }

    func setLLMTemperatureValue(_ value: Double) {
        let clamped = min(max(value, 0.0), 2.0)
        _llmTemperatureValue = clamped
        host?.setUserDefault(clamped, forKey: StorageKeys.llmTemperatureValue)
    }

    // MARK: - Settings View

    var settingsView: AnyView? {
        AnyView(AIMLAPISettingsView(plugin: self))
    }

    func setApiKey(_ key: String) {
        _apiKey = key
        if let host {
            do {
                try host.storeSecret(key: StorageKeys.apiKey, value: key)
            } catch {
                print("[AIMLAPIPlugin] Failed to store API key: \(error)")
            }
            host.notifyCapabilitiesChanged()
        }
    }

    func removeApiKey() {
        _apiKey = nil
        if let host {
            do {
                try host.storeSecret(key: StorageKeys.apiKey, value: "")
            } catch {
                print("[AIMLAPIPlugin] Failed to delete API key: \(error)")
            }
            host.notifyCapabilitiesChanged()
        }
    }

    // MARK: - Key Scope

    /// Whether a URL may carry the API key: HTTPS on exactly `api.aimlapi.com`,
    /// no other port, no lookalike or sub-domain.
    static func isTrustedAPIURL(_ url: URL?) -> Bool {
        guard let url,
              url.scheme?.lowercased() == "https",
              url.host?.lowercased() == apiHost,
              url.port == nil || url.port == 443,
              url.user == nil, url.password == nil else { return false }
        return true
    }

    /// A request carrying the key, or nil when the URL is not the AI/ML API host.
    static func authorizedRequest(url: URL, apiKey: String) -> URLRequest? {
        guard isTrustedAPIURL(url) else { return nil }
        var request = URLRequest(url: url)
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        return request
    }

    func validateApiKey(_ key: String) async -> Bool {
        guard !key.isEmpty,
              let url = URL(string: Self.keyCheckURL),
              var request = Self.authorizedRequest(url: url, apiKey: key) else { return false }
        request.timeoutInterval = 10

        do {
            let (_, response) = try await PluginHTTPClient.data(for: request)
            guard let httpResponse = response as? HTTPURLResponse,
                  Self.isTrustedAPIURL(httpResponse.url ?? url) else { return false }
            return httpResponse.statusCode == 200
        } catch {
            return false
        }
    }

    func setFetchedModels(_ models: [AIMLAPIFetchedModel]) {
        _fetchedModels = models
        if let data = try? JSONEncoder().encode(models) {
            host?.setUserDefault(data, forKey: StorageKeys.fetchedModels)
        }
        host?.notifyCapabilitiesChanged()
    }

    func fetchModels() async -> [AIMLAPIFetchedModel] {
        guard let url = URL(string: Self.modelsURL) else { return [] }
        var request = URLRequest(url: url)
        request.timeoutInterval = 15

        do {
            let (data, response) = try await PluginHTTPClient.data(for: request)
            guard let httpResponse = response as? HTTPURLResponse,
                  httpResponse.statusCode == 200 else { return [] }
            return try Self.parseModelCatalog(data)
        } catch {
            return []
        }
    }

    /// The chat models of the catalog that take and return text, sorted by name.
    /// Image, video, audio and embedding models, and chat models that only
    /// return images, are left out.
    static func parseModelCatalog(_ data: Data) throws -> [AIMLAPIFetchedModel] {
        let decoded = try JSONDecoder().decode(AIMLAPIModelsResponse.self, from: data)
        var seen = Set<String>()
        return decoded.data
            .filter { model in
                guard model.type == chatCompletionsType else { return false }
                guard let modalities = model.modalities else { return true }
                return (modalities.input?.contains("text") ?? true)
                    && (modalities.output?.contains("text") ?? true)
            }
            .filter { seen.insert($0.id).inserted }
            .map { AIMLAPIFetchedModel(id: $0.id, displayName: $0.info?.name) }
            .sorted {
                let lhs = $0.displayName ?? $0.id
                let rhs = $1.displayName ?? $1.id
                if lhs.localizedCaseInsensitiveCompare(rhs) == .orderedSame {
                    return $0.id < $1.id
                }
                return lhs.localizedCaseInsensitiveCompare(rhs) == .orderedAscending
            }
    }
}

// MARK: - Catalog

private struct AIMLAPIModelsResponse: Decodable {
    let data: [AIMLAPIAPIModel]
}

private struct AIMLAPIAPIModel: Decodable {
    struct Info: Decodable {
        let name: String?
    }

    struct Modalities: Decodable {
        let input: [String]?
        let output: [String]?
    }

    let id: String
    let type: String?
    let info: Info?
    let modalities: Modalities?
}

struct AIMLAPIFetchedModel: Codable, Sendable, Equatable {
    let id: String
    let displayName: String?
}

// MARK: - Settings View

private struct AIMLAPISettingsView: View {
    let plugin: AIMLAPIPlugin
    @State private var apiKeyInput = ""
    @State private var isValidating = false
    @State private var validationResult: Bool?
    @State private var showApiKey = false
    @State private var selectedModel: String = ""
    @State private var llmTemperatureMode: PluginLLMTemperatureMode = .providerDefault
    @State private var llmTemperatureValue: Double = 0.3
    @State private var fetchedModels: [AIMLAPIFetchedModel] = []
    private let bundle = Bundle(for: AIMLAPIPlugin.self)

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            // API Key Section
            VStack(alignment: .leading, spacing: 8) {
                Text("API Key", bundle: bundle)
                    .font(.headline)

                HStack(spacing: 8) {
                    if showApiKey {
                        TextField("API Key", text: $apiKeyInput)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(.body, design: .monospaced))
                            .accessibilityLabel(Text("API Key", bundle: bundle))
                    } else {
                        SecureField("API Key", text: $apiKeyInput)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityLabel(Text("API Key", bundle: bundle))
                    }

                    Button {
                        showApiKey.toggle()
                    } label: {
                        Image(systemName: showApiKey ? "eye.slash" : "eye")
                    }
                    .buttonStyle(.borderless)
                    .accessibilityLabel(showApiKey ? Text("Hide API key", bundle: bundle) : Text("Show API key", bundle: bundle))

                    if plugin.isAvailable {
                        Button(String(localized: "Remove", bundle: bundle)) {
                            apiKeyInput = ""
                            validationResult = nil
                            plugin.removeApiKey()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .foregroundStyle(.red)
                        .accessibilityLabel(Text("Remove API key", bundle: bundle))
                    } else {
                        Button(String(localized: "Save", bundle: bundle)) {
                            saveApiKey()
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .disabled(apiKeyInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        .accessibilityLabel(Text("Save API key", bundle: bundle))
                    }
                }

                if isValidating {
                    HStack(spacing: 4) {
                        ProgressView().controlSize(.small)
                        Text("Validating...", bundle: bundle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                } else if let result = validationResult {
                    HStack(spacing: 4) {
                        Image(systemName: result ? "checkmark.circle.fill" : "xmark.circle.fill")
                            .foregroundStyle(result ? .green : .red)
                            .accessibilityHidden(true)
                        Text(result ? String(localized: "Valid API Key", bundle: bundle) : String(localized: "Invalid API Key", bundle: bundle))
                            .font(.caption)
                            .foregroundStyle(result ? .green : .red)
                    }
                }

                Link(String(localized: "Get API Key", bundle: bundle),
                     destination: URL(string: AIMLAPIPlugin.apiKeysURL)!)
                    .font(.caption)
            }

            if plugin.isAvailable {
                Divider()

                // LLM Model Selection
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("LLM Model", bundle: bundle)
                            .font(.headline)

                        Spacer()

                        Button {
                            refreshModels()
                        } label: {
                            Label(String(localized: "Refresh", bundle: bundle), systemImage: "arrow.clockwise")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .accessibilityLabel(Text("Refresh LLM models", bundle: bundle))
                    }

                    Picker(String(localized: "LLM Model", bundle: bundle), selection: $selectedModel) {
                        ForEach(plugin.supportedModels, id: \.id) { model in
                            Text(model.displayName).tag(model.id)
                        }
                    }
                    .labelsHidden()
                    .onChange(of: selectedModel) {
                        plugin.selectLLMModel(selectedModel)
                    }

                    if fetchedModels.isEmpty {
                        Text("Using default models. Press Refresh to fetch all available models.", bundle: bundle)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Divider()

                VStack(alignment: .leading, spacing: 8) {
                    Text("Temperature", bundle: bundle)
                        .font(.headline)

                    Picker(String(localized: "Temperature Mode", bundle: bundle), selection: $llmTemperatureMode) {
                        Text("Provider Default", bundle: bundle).tag(PluginLLMTemperatureMode.providerDefault)
                        Text("Custom", bundle: bundle).tag(PluginLLMTemperatureMode.custom)
                    }
                    .onChange(of: llmTemperatureMode) {
                        plugin.setLLMTemperatureMode(llmTemperatureMode)
                    }

                    if llmTemperatureMode == .custom {
                        HStack {
                            Text("Temperature", bundle: bundle)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text(llmTemperatureValue, format: .number.precision(.fractionLength(2)))
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }

                        Slider(value: $llmTemperatureValue, in: 0...2, step: 0.1)
                            .onChange(of: llmTemperatureValue) {
                                plugin.setLLMTemperatureValue(llmTemperatureValue)
                            }
                            .accessibilityLabel(Text("Temperature", bundle: bundle))
                    }
                }
            }

            Text("API keys are stored securely in the Keychain", bundle: bundle)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding()
        .onAppear {
            if let key = plugin._apiKey, !key.isEmpty {
                apiKeyInput = key
            }
            selectedModel = plugin.selectedLLMModelId ?? AIMLAPIPlugin.defaultModelIdValue
            llmTemperatureMode = plugin.llmTemperatureMode
            llmTemperatureValue = plugin.llmTemperatureValue
            fetchedModels = plugin._fetchedModels
        }
    }

    private func saveApiKey() {
        let trimmedKey = apiKeyInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedKey.isEmpty else { return }

        plugin.setApiKey(trimmedKey)

        isValidating = true
        validationResult = nil
        Task {
            let isValid = await plugin.validateApiKey(trimmedKey)
            if isValid {
                let models = await plugin.fetchModels()
                await MainActor.run {
                    isValidating = false
                    validationResult = true
                    if !models.isEmpty {
                        fetchedModels = models
                        plugin.setFetchedModels(models)
                    }
                }
            } else {
                await MainActor.run {
                    isValidating = false
                    validationResult = false
                }
            }
        }
    }

    private func refreshModels() {
        Task {
            let models = await plugin.fetchModels()
            await MainActor.run {
                if !models.isEmpty {
                    fetchedModels = models
                    plugin.setFetchedModels(models)
                    if !models.contains(where: { $0.id == selectedModel }),
                       let first = models.first(where: { $0.id == AIMLAPIPlugin.defaultModelIdValue }) ?? models.first {
                        selectedModel = first.id
                        plugin.selectLLMModel(first.id)
                    }
                }
            }
        }
    }
}
