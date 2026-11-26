#[allow(dead_code)]
pub fn private_tempdir() -> std::io::Result<tempfile::TempDir> {
    private_tempdir_builder().tempdir()
}

pub fn private_tempdir_builder() -> tempfile::Builder<'static, 'static> {
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder
}
