# Security

`loadcast` reads public datasets and writes local files; it has no network service. The one network
action is `loadcast fetch`, which downloads files pinned to an exact upstream commit and refuses any
file whose SHA-256 does not match the manifest shipped in the package.

To report a vulnerability, use GitHub's private vulnerability reporting: open the **Security** tab
of the repository and click **Report a vulnerability**. Please do not file public issues for
security problems.
