%% export_burst_model_for_python
% Run once in MATLAB (in this repository's folder). Writes the trees of the ECG
% burst model (ECGBurstModel.mat, a TreeBagger object that only MATLAB can
% read) as plain arrays to ECGBurstModel_python.mat, which
% A_Parent_Align_Heka_Pupil_Inscopix.py uses to label the laser trains with
% exactly the same model. It is also copied into OptoCardioInscopixCellFinderPYTHON
% (where the Python scripts are) when that repository is next to this one.
% Commit ECGBurstModel_python.mat afterwards.
%
% Without MATLAB: export_burst_model_python.py in OptoCardioInscopixCellFinderPYTHON
% writes the same file (without MATLAB's test scores).
%
% Run it again whenever ECGBurstModel.mat is retrained.

here = fileparts(mfilename('fullpath'));
if isempty(here), here = pwd; end
loaded = load(fullfile(here, 'ECGBurstModel.mat'), 'model');
model  = loaded.model;
forest = model.rf;

nTrees = forest.NumTrees;
treeCutVar     = cell(1, nTrees);   % predictor (1-based column of model.features), 0 = leaf
treeCutPoint   = cell(1, nTrees);   % x < cut -> left child, else right child
treeChildren   = cell(1, nTrees);   % [left right] node numbers (1-based), 0 = none
treeClassProb  = cell(1, nTrees);   % class probabilities of every node
treeClassNames = cell(1, nTrees);
for treeLoop = 1:nTrees
    tree = forest.Trees{treeLoop};
    cutNames = tree.CutPredictor;
    cutVar   = zeros(numel(cutNames), 1);
    for nodeLoop = 1:numel(cutNames)
        if ~isempty(cutNames{nodeLoop})
            cutVar(nodeLoop) = find(strcmp(tree.PredictorNames, cutNames{nodeLoop}), 1);
        end
    end
    if any(~ismember(tree.CutType(cutVar > 0), {'continuous'}))
        error('Tree %d has categorical splits, which the Python port does not handle.', treeLoop);
    end
    if ~isempty(tree.SurrogateCutPredictor) && any(~cellfun(@isempty, tree.SurrogateCutPredictor))
        warning('Tree %d has surrogate splits; the Python port ignores them (missing values stop at the node).', treeLoop);
    end
    treeCutVar{treeLoop}     = cutVar;
    treeCutPoint{treeLoop}   = tree.CutPoint;
    treeChildren{treeLoop}   = tree.Children;
    treeClassProb{treeLoop}  = tree.ClassProbability;
    treeClassNames{treeLoop} = cellstr(tree.ClassNames);
end

pyModel = struct();
pyModel.nTrees         = nTrees;
pyModel.treeCutVar     = treeCutVar;
pyModel.treeCutPoint   = treeCutPoint;
pyModel.treeChildren   = treeChildren;
pyModel.treeClassProb  = treeClassProb;
pyModel.treeClassNames = treeClassNames;
pyModel.classNames     = cellstr(forest.ClassNames);
pyModel.features       = cellstr(model.features);
pyModel.noiseThr       = model.noiseThr;
pyModel.reviewBelow    = model.reviewBelow;
if isfield(model, 'minKeep')
    pyModel.minKeep    = model.minKeep;
    pyModel.minMisfire = model.minMisfire;
else
    pyModel.minKeep    = 0;
    pyModel.minMisfire = 0;
end

% Check data: inputs spread over every feature's split points (10% missing),
% with TreeBagger's own scores, so the Python side can confirm on loading
% that it walks the trees the same way
nFeatures = numel(pyModel.features);
nCheck    = 500;
xCheck    = zeros(nCheck, nFeatures);
rng(1);
for featureLoop = 1:nFeatures
    cuts = [];
    for treeLoop = 1:nTrees
        cuts = [cuts; treeCutPoint{treeLoop}(treeCutVar{treeLoop} == featureLoop)]; %#ok<AGROW>
    end
    if isempty(cuts), cuts = 0; end
    span = max(cuts) - min(cuts) + 1;
    xCheck(:, featureLoop) = min(cuts) - 0.1 * span + rand(nCheck, 1) * 1.2 * span;
end
xCheck(rand(size(xCheck)) < 0.1) = NaN;
[~, scoreForest] = predict(forest, xCheck);
pyModel.checkX     = xCheck;
pyModel.checkScore = scoreForest;          % columns in pyModel.classNames order

outFile = fullfile(here, 'ECGBurstModel_python.mat');
save(outFile, 'pyModel', '-v7');
fprintf('Saved %s (%d trees).\n', outFile, nTrees);

% Also copy it into OptoCardioInscopixCellFinderPYTHON (where the Python script is)
% when that repository is cloned next to this one
cellFinder = fullfile(fileparts(here), 'OptoCardioInscopixCellFinderPYTHON');
if ~isfolder(cellFinder)                     % a clone made before the rename
    cellFinder = fullfile(fileparts(here), 'OptoCardioInscopixCellFinder');
end
if isfolder(cellFinder)
    copyfile(outFile, fullfile(cellFinder, 'ECGBurstModel_python.mat'));
    fprintf('Copied it to %s\n', cellFinder);
    fprintf('Commit and push it in both repositories.\n');
else
    fprintf(['OptoCardioInscopixCellFinderPYTHON not found next to this folder: copy ' ...
             'ECGBurstModel_python.mat there by hand, then commit and push it.\n']);
end
