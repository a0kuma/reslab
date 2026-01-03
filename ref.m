function detect_colorblocks_v5_rotate_crop(imgPath) %
        v5 : % -Foreground mask by Lab
    - distance % -Split LEFT / RIGHT by X -
    projection valley % -For each side : keep largest CC %
        -Instead of PCA quad warp : rotate column to upright using Orientation,
    then crop BoundingBox % -Split ROI into 6 blocks and save % -ALL debug saved
    ,
    no display

        if nargin < 1 imgPath = "image.png";
end

    outRoot = "debug_v5";
leftDir = fullfile(outRoot, "07_left_blocks");
rightDir = fullfile(outRoot, "08_right_blocks");
mkdirIfNeeded(outRoot);
mkdirIfNeeded(leftDir);
mkdirIfNeeded(rightDir);

origDefault = get(0, 'DefaultFigureVisible');
set(0, 'DefaultFigureVisible', 'off');
cleanupObj = onCleanup(@() set(0, 'DefaultFigureVisible', origDefault));

I = imread(imgPath);
imwrite(I, fullfile(outRoot, "00_original.png"));
[ H, W, ~] = size(I);

%% 1) Foreground mask (Lab distance)
Lab = rgb2lab(I);
L = Lab( :, :, 1);
A = Lab( :, :, 2);
B = Lab( :, :, 3);

band = 25;
border = false(H, W);
border(1 : band, :) = true;
border(end - band + 1 : end, :) = true;
border( :, 1 : band) = true;
border( :, end - band + 1 : end) = true;

Lbg = median(L(border), 'all');
Abg = median(A(border), 'all');
Bbg = median(B(border), 'all');

D = sqrt((L - Lbg).^ 2 + (A - Abg).^ 2 + (B - Bbg).^ 2);
Dn = mat2gray(D);

tOtsu = graythresh(Dn);
t = max(tOtsu, 0.08);

maskFG = Dn > t;
maskFG = imopen(maskFG, strel('disk', 2));
maskFG = imclose(maskFG, strel('disk', 6));
maskFG = imfill(maskFG, 'holes');

imwrite(uint8(maskFG) * 255, fullfile(outRoot, "01_foreground_mask.png"));

%% 2) Split by X projection
projX = sum(maskFG,1);
projXs = movmean(double(projX), 31);

fig = figure('Visible', 'off');
plot(projX);
hold on;
plot(projXs, 'LineWidth', 2);
title('X projection (raw + smoothed)');
xlabel('x');
ylabel('sum(maskFG)');
legend('raw', 'smoothed');
grid on;
saveFig(fig, fullfile(outRoot, "02_x_projection.png"));

[ ~, p1 ] = max(projXs);
minSep = round(0.20 * W);
projTmp = projXs;
lo = max(1, p1 - minSep);
hi = min(W, p1 + minSep);
projTmp(lo : hi) = -Inf;
[ ~, p2 ] = max(projTmp);

pL = min(p1, p2);
pR = max(p1, p2);
seg = projXs(pL : pR);
[ ~, idxMin ] = min(seg);
splitX = pL + idxMin - 1;

fprintf('Projection peaks: pL=%d, pR=%d, splitX=%d\n', pL, pR, splitX);

[ Xgrid, ~] = meshgrid(1 : W, 1 : H);
maskLeftRaw = maskFG & (Xgrid <= splitX);
maskRightRaw = maskFG & (Xgrid > splitX);

imwrite(uint8(maskLeftRaw) * 255, fullfile(outRoot, "03_left_raw_mask.png"));
imwrite(uint8(maskRightRaw) * 255, fullfile(outRoot, "04_right_raw_mask.png"));

fig = figure('Visible', 'off');
imshow(I);
hold on;
xline(splitX, 'y', 'LineWidth', 2);
title(sprintf('Split line x=%d', splitX));
hold off;
saveFig(fig, fullfile(outRoot, "05_split_line_overlay.png"));

%% 3) Largest CC per side
maskLeft  = keepLargestCC(maskLeftRaw);
maskRight = keepLargestCC(maskRightRaw);

imwrite(uint8(maskLeft) * 255, fullfile(outRoot, "06_left_largestCC.png"));
imwrite(uint8(maskRight) * 255, fullfile(outRoot, "07_right_largestCC.png"));

aL = nnz(maskLeft);
aR = nnz(maskRight);
fprintf('Left column pixels=%d, Right column pixels=%d\n', aL, aR);

fig = figure('Visible', 'off');
imshow(I);
hold on;
visboundaries(maskLeft, 'Color', 'g', 'LineWidth', 1.5);
visboundaries(maskRight, 'Color', 'y', 'LineWidth', 1.5);
title('Largest CC per side');
hold off;
saveFig(fig, fullfile(outRoot, "08_columns_overlay.png"));

%% 4) Rotate-to-upright + crop (NO quad warp)
[leftROI, leftInfo]   = rotateCropColumn(I, maskLeft,  outRoot, "left");
[ rightROI, rightInfo ] = rotateCropColumn(I, maskRight, outRoot, "right");

imwrite(leftROI, fullfile(outRoot, "10_left_upright_roi.png"));
imwrite(rightROI, fullfile(outRoot, "11_right_upright_roi.png"));

%% 5) Split into 6 blocks (top->bottom)
splitAndSave(leftROI,  6, leftDir);
splitAndSave(rightROI, 6, rightDir);

saveBlocksMontage(leftDir, fullfile(outRoot, "12_left_blocks_montage.png"));
saveBlocksMontage(rightDir, fullfile(outRoot, "13_right_blocks_montage.png"));

%% 6) Summary
fid = fopen(fullfile(outRoot,"summary.txt"),'w');
fprintf(fid, "Image: %s\n", imgPath);
fprintf(fid, "Background Lab: [%.2f, %.2f, %.2f]\n", Lbg, Abg, Bbg);
fprintf(fid, "Otsu t=%.4f, used t=%.4f\n", tOtsu, t);
fprintf(fid, "pL=%d, pR=%d, splitX=%d\n", pL, pR, splitX);
fprintf(fid, "Left pixels=%d, Right pixels=%d\n", aL, aR);
fprintf(fid, "Left rotation deg=%.3f\n", leftInfo.rotDeg);
fprintf(fid, "Right rotation deg=%.3f\n", rightInfo.rotDeg);
fclose(fid);

disp("v5 DONE: rotate+crop should produce single-color-per-block.");

end

        % %
    == == == == == == == == == == == ==
    = % Helpers % % == == == == == == == == == == == ==
    = function mkdirIfNeeded(p) if ~exist(p, 'dir');
mkdir(p);
end end

    function
    saveFig(fig, path)
try exportgraphics(fig, path, 'Resolution', 200);
catch saveas(fig, path);
end close(fig);
end

    function out = keepLargestCC(mask) CC = bwconncomp(mask);
if CC
  .NumObjects == 0 out = false(size(mask));
return;
end areas = cellfun(@numel, CC.PixelIdxList);
[ ~, k ] = max(areas);
out = false(size(mask));
out(CC.PixelIdxList{k}) = true;
out = imclose(out, strel('disk', 3));
out = imfill(out, 'holes');
end

    function[roi, info] =
        rotateCropColumn(I, mask, outRoot, tag) % Compute orientation,
                  rotate image + mask to upright,
                  then crop bounding box.

                  s = regionprops(mask, 'Orientation', 'BoundingBox', 'Area',
                                  'Centroid');
if isempty (s)
  roi = uint8(zeros(10, 10, 3));
info.rotDeg = 0;
return;
end

        % MATLAB Orientation : angle(deg) between x
    - axis and major axis,
    range[-90, 90] % To make major axis vertical,
    rotate by - (90 - angle) or -(-90 - angle) depending.theta = s.Orientation;
% degrees rotDeg = -(90 - theta);
% bring major axis to vertical

        Irot = imrotate(I, rotDeg, 'bilinear', 'loose');
Mrot = imrotate(mask, rotDeg, 'nearest', 'loose');

imwrite(Irot, fullfile(outRoot, sprintf("09_%s_rotated.png", tag)));
imwrite(uint8(Mrot) * 255,
        fullfile(outRoot, sprintf("09_%s_rotated_mask.png", tag)));

% Crop bounding box on rotated mask s2 =
    regionprops(Mrot, 'BoundingBox', 'Area');
if isempty (s2)
  roi = Irot;
info.rotDeg = rotDeg;
return;
end[~, k] = max([s2.Area]);
bb = s2(k).BoundingBox;
% [x y w h]

    pad = 6;
x1 = max(floor(bb(1)) - pad, 1);
y1 = max(floor(bb(2)) - pad, 1);
x2 = min(ceil(bb(1) + bb(3)) + pad, size(Irot, 2));
y2 = min(ceil(bb(2) + bb(4)) + pad, size(Irot, 1));

roi = Irot(y1 : y2, x1 : x2, :);

% Debug crop overlay fig = figure('Visible', 'off');
imshow(Irot);
hold on;
rectangle('Position', [x1 y1(x2 - x1 + 1)(y2 - y1 + 1)], 'EdgeColor', 'y',
          'LineWidth', 2);
title(sprintf('%s rotated+crop (rot=%.2f deg)', tag, rotDeg));
hold off;
saveFig(fig, fullfile(outRoot, sprintf("09_%s_rotated_crop_overlay.png", tag)));

info.rotDeg = rotDeg;
end

    function splitAndSave(I, n, outDir)[h, ~, ~] = size(I);
bh = floor(h / n);
for
  i = 1 : n y1 = (i - 1) * bh + 1;
if i
  == n y2 = h;
else
  y2 = i * bh;
end block = I(y1 : y2, :, :);
imwrite(block, fullfile(outDir, sprintf("block_%02d.png", i)));
end end

    function saveBlocksMontage(dirPath, outPng) files =
        dir(fullfile(dirPath, "block_*.png"));
if isempty (files)
  , return;
end imgs = cell(1, numel(files));
for
  i = 1 : numel(files) imgs{i} = imread(fullfile(dirPath, files(i).name));
end N = numel(imgs);
cols = ceil(sqrt(N));
rows = ceil(N / cols);
fig = figure('Visible', 'off');
montage(imgs, 'Size', [rows cols]);
title(sprintf('Montage: %s', dirPath), 'Interpreter', 'none');
saveFig(fig, outPng);
end
