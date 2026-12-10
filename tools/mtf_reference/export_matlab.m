function export_matlab(input_json, output_json, reference_directory)
% Export the unmodified pinned MATLAB SFRMAT5 outputs in a fresh MATLAB process.
% Inputs come from: python -m tools.mtf_reference.fixture_set --export-matlab ...
% No MATLAB execution or MATLAB/Python parity is implied by providing this file.

if isfile(output_json)
    error('mtf_reference:OutputExists', 'Use a new output file to preserve the baseline.');
end
inputs = jsondecode(fileread(input_json));
assert(inputs.schema_version == 1, 'Unsupported fixture schema.');
for k = 1:numel(inputs.reference_files)
    entry = inputs.reference_files(k);
    assert(~contains(entry.name, '/') && ~contains(entry.name, '\') ...
        && ~contains(entry.name, '..'), 'Invalid reference filename.');
    actual = file_sha256(fullfile(reference_directory, entry.name));
    assert(strcmp(actual, entry.sha256), 'Pinned reference source has changed: %s', entry.name);
end
old_path = path;
restore_path = onCleanup(@() path(old_path));
addpath(reference_directory, '-begin');
records = cell(1, numel(inputs.cases));
for k = 1:numel(inputs.cases)
    item = inputs.cases(k);
    pixels = reshape(uint8(item.pixels_row_major), item.shape(2), item.shape(1)).';
    if ~item.edge_is_vertical
        pixels = pixels.';
    end
    record = struct('id', item.id, 'pixels_sha256', item.pixels_sha256, ...
        'mask_transposed_input', ~item.edge_is_vertical);
    try
        log = evalc('[status, dat, e, sfr50, fitme, esf, nbin, del2] = sfrmat5(1, 1, double(pixels), 5, 0);');
        record.outcome = 'returned';
        record.status = status;
        record.dat = pack_array(dat);
        record.efficiency = pack_array(e);
        record.sfr50 = pack_array(sfr50);
        record.fit = pack_array(fitme);
        record.esf = pack_array(esf);
        record.nbin = nbin;
        record.del2 = pack_array(del2);
        record.stdout = log;
    catch failure
        record.outcome = 'exception';
        record.error_type = failure.identifier;
        record.error = failure.message;
    end
    records{k} = record;
end
bundle = struct('schema_version', 1, 'reference_kind', 'author_matlab', ...
    'matlab_executed', true, 'matlab_parity_verified', false, ...
    'source_archive_sha256', inputs.reference_archive_sha256, ...
    'inputs_manifest_sha256', inputs.inputs_manifest_sha256, ...
    'profile', struct('io', 1, 'del', 1, 'npol', 5, 'wflag', 0), ...
    'runtime', struct('version', version, 'computer', computer), ...
    'cases', {records});
file = fopen(output_json, 'w', 'n', 'UTF-8');
assert(file >= 0, 'Cannot create output file.');
close_file = onCleanup(@() fclose(file));
fprintf(file, '%s\n', jsonencode(bundle, 'PrettyPrint', true, 'ConvertInfAndNaN', true));
end

function record = pack_array(values)
% Store row-major values and retain the distinction between NaN and +/-Inf.
values = double(values);
flat = reshape(values.', 1, []);
record = struct('shape', size(values), 'values', flat, ...
    'nan_indices', find(isnan(flat)) - 1, ...
    'positive_infinity_indices', find(isinf(flat) & flat > 0) - 1, ...
    'negative_infinity_indices', find(isinf(flat) & flat < 0) - 1);
end

function digest = file_sha256(filename)
file = fopen(filename, 'rb');
assert(file >= 0, 'Missing reference file: %s', filename);
close_file = onCleanup(@() fclose(file));
bytes = fread(file, Inf, '*uint8');
engine = java.security.MessageDigest.getInstance('SHA-256');
engine.update(typecast(bytes, 'int8'));
digest = lower(reshape(dec2hex(typecast(engine.digest(), 'uint8'), 2).', 1, []));
end
