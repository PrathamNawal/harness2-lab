// Cloudflare Worker in front of the support agent container.
// Every request is forwarded to one container instance running the Agno AgentOS server.
import { Container, getContainer } from "@cloudflare/containers";

interface Env {
  SUPPORT_AGENT: DurableObjectNamespace<SupportAgentContainer>;
  GROQ_API_KEY: string;      // set with: npx wrangler secret put GROQ_API_KEY
  OS_SECURITY_KEY: string;   // set with: npx wrangler secret put OS_SECURITY_KEY
}

export class SupportAgentContainer extends Container<Env> {
  defaultPort = 8080;           // the agent listens on 0.0.0.0:8080 (see Dockerfile)
  sleepAfter = "15m";           // stop the container after 15 idle minutes to save cost
  pingEndpoint = "container/health";

  constructor(ctx: DurableObjectState<{}>, env: Env) {
    super(ctx, env);
    // Secrets are handed to the container at start-up. They never go into the image.
    this.envVars = {
      GROQ_API_KEY: env.GROQ_API_KEY,
      OS_SECURITY_KEY: env.OS_SECURITY_KEY,
    };
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    // One named instance, so chat sessions and the action log live in one place.
    return getContainer(env.SUPPORT_AGENT, "main").fetch(request);
  },
};
