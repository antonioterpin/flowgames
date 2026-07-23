/**
 * commitlint configuration.
 *
 * `.github/workflows/commit-lint.yaml` has always passed
 * `configFile: commitlint.config.js`, but the file did not exist, so
 * commitlint silently fell back to its built-in defaults. This makes the
 * reference resolve and puts the rules under our control.
 *
 * Rules match `.gitmessage`: a conventional `<type>(<scope>): <subject>`
 * header, with the body wrapped.
 */
module.exports = {
    extends: ["@commitlint/config-conventional"],

    // `defaultIgnores` stays on, which already skips merge and revert commits.
    ignores: [
        // Dependabot writes an unwrapped one-line summary ("Updates the
        // requirements on [pkg](url) to permit the latest version.") that runs
        // well past body-max-line-length, and it cannot be configured to wrap.
        // Every dependabot merge therefore turned main red on a commit nobody
        // authored. Skip bot commits rather than loosening the limit for humans.
        (message) => /^Signed-off-by: dependabot\[bot\]/m.test(message),
        (message) => /^Signed-off-by: .*\[bot\]/m.test(message),
    ],
};
