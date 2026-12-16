import { FileFeedbackSink, registerSendFeedbackTool, type McpServerLike } from "@humax-os/sdk";

const tools = new Map<string, unknown>();
const server: McpServerLike = { addTool: (def, handler) => { tools.set(def.name, handler); } };
registerSendFeedbackTool(server, {
  sink: new FileFeedbackSink(),
  contextProvider: () => ({ turn_id: "turn-1", principal_id: "svc-bot", on_behalf_of: "alex@example.com", acl_visibility: "user" }),
});
