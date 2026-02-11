clear all
close all 
clc
L = 4;
N = 1024;
dt = L /(N-1);
t = -1:dt:1;

f = sin(pi*t/2);

A0 = 0 ;
% A0 = sum(f.*sin(pi*t/2)*dt*2/L);
fFS = A0/2;
for k=1:800
     Ak = sum(f.*cos(2*pi*k*t/L))*dt*2/L ;
     Bk = sum(f.*sin(2*pi*k*t/L))*dt*2/L ;
     fFS = fFS + Ak*cos(2*k*pi*t/L) + Bk*sin(2*k*pi*t/L);
end
plot(t,f,'b-','LineWidth',3) , hold on
xlim([-2.0, 2.0]);
ylim([-1.0, 1.0]);
plot(t,fFS,'r','LineWidth',1) ;
xlim([-2.0, 2.0]);
ylim([-1.0, 1.0]);
%MAHDI_AGHAIE
