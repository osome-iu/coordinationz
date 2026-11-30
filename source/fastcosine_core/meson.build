c_sources = files(
    'fastcosine_core.c',
    'cxnetwork/fib.c',
    'cxnetwork/CVSet.c',
    'cxnetwork/CVSimpleQueue.c',
    'cxnetwork/CVNetwork.c',
    'cxnetwork/CVDictionary.c',
    'cxnetwork/CVDistribution.c',
    'cxnetwork/CVNetworkCentrality.c',
)

numpy_include = run_command(py3, '-c', 'import numpy; print(numpy.get_include())', check: true).stdout().strip()
extension_deps = [declare_dependency(
    include_directories: include_directories(numpy_include),
    compile_args: ['-DNPY_NO_DEPRECATED_API=NPY_1_9_API_VERSION'],
)]
if host_system not in ['darwin', 'windows']
    extension_deps += [dependency('openmp')]
endif

py3.extension_module(
    'fastcosine_core',
    sources: c_sources,
    install: true,
    subdir: 'coordinationz',
    dependencies: extension_deps,
)
