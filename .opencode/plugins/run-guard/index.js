import { Plugin } from "@opencode/plugin";

import { assertShellAllowed } from "./guard.js";

export default Plugin.define({
	id: "run-guard",
	setup(ctx) {
		ctx.tool.hook("execute.before", (event) => {
			if (event.tool !== "shell" && event.tool !== "bash") return;
			try {
				assertShellAllowed(event.input);
			} catch (error) {
				throw new Error(`run-guard: ${error instanceof Error ? error.message : String(error)}`);
			}
		});
	},
});
