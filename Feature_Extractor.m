% --- تعیین تعداد نمونه‌ها بر اساس تصاویر ---
img_files = dir(fullfile('Train_Images', '*.jpg'));
num_samples = length(img_files);
disp(['تعداد تصاویر: ', num2str(num_samples)]);

% --- بارگذاری داده‌های اصلی ---
load('Trainset.mat');

% --- اگر meas/label خالی هستند یا سطر کمتری دارند ---
if isempty(meas) || size(meas, 1) ~= num_samples
    meas = zeros(num_samples, 1); % ماتریس اولیه با ابعاد صحیح
end

if isempty(label) || size(label, 1) ~= num_samples
    label = zeros(num_samples, 1); % ماتریس اولیه با ابعاد صحیح
end

% --- ماتریس‌های ویژگی‌های جدید ---
Area_train = zeros(num_samples, 1);
Perimeter_train = zeros(num_samples, 1);
Eccentricity_train = zeros(num_samples, 1);
Solidity_train = zeros(num_samples, 1);
FFT_train = zeros(num_samples, 50);

% --- حلقه پردازش تصاویر ---
for i = 1:num_samples
    try
        disp(['پردازش تصویر شماره ', num2str(i)]);
        img_path = fullfile('Train_Images', sprintf('image_%d.jpg', i));
        
        % بررسی وجود فایل
        if ~exist(img_path, 'file')
            error(['تصویر شماره ', num2str(i), ' یافت نشد!']);
        end
        
        I = imread(img_path);
        
        % تبدیل به Grayscale (اگر لازم است)
        if size(I, 3) == 3
            I = im2gray(I);
        end
        
        % پیش‌پردازش و بخش‌بندی
        gray = imdiffusefilt(I, 'NumberOfIterations', 10);
        BW = imbinarize(gray, 'global');
        BW = bwareaopen(BW, 100);
        BW = imfill(BW, 'holes');
        
        % انتخاب بزرگترین ناحیه
        CC = bwconncomp(BW);
        stats = regionprops(CC, 'Area');
        [~, idx] = max([stats.Area]);
        seg_img = ismember(labelmatrix(CC), idx);
        
        % استخراج ویژگی‌ها
        stats = regionprops(seg_img, 'Area', 'Perimeter', 'Eccentricity', 'Solidity');
        Area_train(i) = stats.Area;
        Perimeter_train(i) = stats.Perimeter;
        Eccentricity_train(i) = stats.Eccentricity;
        Solidity_train(i) = stats.Solidity;
        
        % ویژگی FFT
        fft_features = abs(fft2(double(seg_img)));
        fft_features = fft_features(1:50);
        FFT_train(i, :) = fft_features;
        
    catch ME
        disp(['خطا در تصویر شماره ', num2str(i), ': ', ME.message]);
        continue;
    end
end

% --- ساخت ماتریس‌های نهایی ---
meas_new = [meas, Area_train, Perimeter_train, Eccentricity_train, Solidity_train, FFT_train];
label_new = label;

% --- ذخیره داده‌ها ---
save('New_Trainset.mat', 'meas_new', 'label_new');
disp('عملیات با موفقیت انجام شد!');