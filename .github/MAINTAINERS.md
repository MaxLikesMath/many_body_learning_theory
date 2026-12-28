# Maintaining the repository

## Access and everyday edits

`MaxLikesMath` owns this repository. Keep **Settings > Collaborators** limited
to people you intend to trust with write access. Public visibility lets people
read and fork the repository and propose pull requests; it does not grant
write or merge access. Changes to someone else's fork do not change this copy.

The active protection settings exempt repository administrators from review
and status-check requirements. As the owner, you can continue ordinary edits:

```sh
git switch main
git pull --ff-only origin main
# Edit files and run the relevant checks.
git add <paths-you-changed>
git commit -m "Describe the change"
git push origin main
```

Other collaborators, if you add any, must use pull requests, obtain a code-owner
approval, pass the `build` check, and resolve review conversations. New commits
dismiss old approvals. `.github/CODEOWNERS` names `MaxLikesMath` for every file,
including workflow and ownership changes. Administrators can change or bypass
review rules, so grant admin access only to someone you trust equally.

## Publication and protection status

The repository is public, and classic branch protection is active for `main`.
Only `MaxLikesMath` currently has write access. The active rule matches
[main-protection.json](main-protection.json): owner reviews and the `build`
check are required for other collaborators, force pushes and branch deletions
are disabled, and administrators retain their direct-edit exemption.

Actions requires approval for workflows from all external contributors. Its
default token permissions are read-only, and workflow pull-request approval is
disabled. GitHub reports no errors in `.github/CODEOWNERS`.

Editing the JSON does not update GitHub automatically. CODEOWNERS requires the
active branch protection rule to enforce reviews. The steps below document
publication and how to reapply these settings if needed; publication is already
complete. Review existing settings before replacing them.

1. Review the files, all branches/tags and their history, and Actions logs and
   artifacts for anything you do not want to publish. Visibility applies to the
   entire repository, not only `main`. Choose a license separately if you want
   to grant reuse permissions; this preparation does not select a license.
2. When ready to publish, open **Settings > General > Danger Zone > Change
   repository visibility** and select public. Code, history, and Actions logs
   become publicly visible. This step requires a deliberate owner decision.
3. Immediately apply the prepared `main` branch protection. With the GitHub CLI
   installed and authenticated as the owner, run this from the repository root:

   ```sh
   gh api --method PUT repos/MaxLikesMath/many_body_learning_theory/branches/main/protection --input .github/main-protection.json
   ```

   This command replaces classic protection settings for `main`. Review any
   existing protection before using it later. It does not change visibility.
   An account upgrade supporting private branch protection would also allow
   applying this configuration before publication.
4. In **Settings > Actions > General**, require approval for workflows from
   **all outside collaborators**. Keep workflow permissions at **Read repository
   contents and packages**, and leave **Allow GitHub Actions to create and
   approve pull requests** disabled. Review proposed code, including workflows,
   before approving a run. Continue using GitHub-hosted runners for public PRs.
5. Verify **Settings > Collaborators** still lists only intended writers, and
   **Settings > Branches** shows the protection rule for `main`.

To configure protection through the web UI instead, add a classic rule for
`main` under **Settings > Branches**. Require pull requests, one approval,
code-owner reviews, dismissal of stale approvals, the passing `build` status
check, and conversation resolution. Leave **Do not allow bypassing the above
settings**, force pushes, and deletions unchecked. Leave strict/up-to-date
status checks disabled, matching the JSON. The administrator exemption keeps
the owner's direct-edit workflow available.

## CI safeguards

The Lean workflow uses a read-only token, pins third-party actions to commit
hashes, and disables checkout credential persistence. Keep these safeguards
when changing CI. Avoid privileged `pull_request_target` execution of PR code
and do not add repository secrets to workflows that run untrusted PR code.

## References

- [GitHub repository access](https://docs.github.com/en/account-and-profile/setting-up-and-managing-your-personal-account-on-github/managing-access-to-your-personal-repositories/permission-levels-for-a-personal-account-repository)
- [Protected branches and administrator exemptions](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
- [Code owners and required reviews](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners)
- [Visibility changes](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility)
- [Reviewing workflows from forks](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks)
