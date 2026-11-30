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
    compile_args: ['-DNPY_NO_DEPRECATED_API=NPY_1_9_API_VERSION', '-DCV_USE_OPENMP=1'],
)]
openmp_prefix = get_option('openmp_prefix')
if host_system == 'darwin' and openmp_prefix != ''
    cc = meson.get_compiler('c')
    omp = declare_dependency(
        compile_args: ['-Xpreprocessor', '-fopenmp'],
        include_directories: include_directories(openmp_prefix / 'include'),
        dependencies: cc.find_library('omp', dirs: [openmp_prefix / 'lib'], required: true),
    )
else
    omp = dependency('openmp', required: true)
endif
extension_deps += [omp]

py3.extension_module(
    'fastcosine_core',
    sources: c_sources,
    install: true,
    subdir: 'coordinationz',
    dependencies: extension_deps,
)
