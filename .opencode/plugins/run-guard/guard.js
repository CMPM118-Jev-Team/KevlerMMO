export const MAX_FOREGROUND_TIMEOUT_MS = 300_000;

/**
 * Reject shell inputs that can strand a tool call indefinitely.
 * Long or paid work belongs in `./mmo job submit`, which detaches and logs.
 */
export function assertShellAllowed(input) {
	const timeout = input?.timeout;
	if (input?.background === true) {
		throw new Error("background shell calls are disabled; use `./mmo job submit`");
	}
	if (timeout === 0) {
		throw new Error("timeout: 0 is disabled; use a bounded timeout");
	}
	if (timeout !== undefined) {
		if (typeof timeout !== "number" || !Number.isFinite(timeout) || timeout < 0) {
			throw new Error("timeout must be a positive number of milliseconds");
		}
		if (timeout > MAX_FOREGROUND_TIMEOUT_MS) {
			throw new Error(
				`foreground timeout ${timeout}ms exceeds ${MAX_FOREGROUND_TIMEOUT_MS}ms; ` +
					"run long work with `./mmo job submit`",
			);
		}
	}
	const command = typeof input?.command === "string" ? input.command : "";
	if (/(^|[^&])&\s*$/.test(command)) {
		throw new Error("shell backgrounding with '&' is disabled; use `./mmo job submit`");
	}
}
